"""Bounded local PCA; no plan snapping. Signed offsets are candidates, not survey findings."""

from pathlib import Path
import numpy as np, json, csv, cv2, time
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from vision_progress.evidence import export


def smooth(p, cap=0.005):
    tree = cKDTree(p)
    corrected = p.copy()
    for start in range(0, len(p), 24000):
        a = p[start : start + 24000]
        d, I = tree.query(a, 18, workers=3)
        n = p[I]
        c = n.mean(1)
        n -= c[:, None, :]
        v, U = np.linalg.eigh(n.transpose(0, 2, 1) @ n)
        normal = U[:, :, 0]
        distance = ((a - c) * normal).sum(1)
        valid = (
            (d[:, -1] < 0.04)
            & (v[:, 0] < 0.07 * v[:, 1])
            & (v[:, 1] > 0.10 * v[:, 2])
            & (abs(distance) < 0.015)
        )
        corrected[start : start + len(a)] -= (
            np.clip(distance, -cap, cap)[:, None] * normal * valid[:, None]
        )
    return corrected


def signed(parts, solids):
    rows = []
    for el in solids:
        if el["material"] != "Block":
            continue
        c = np.array(el["center"])
        d = np.array(el["size"])
        a = int(np.argmin(d[:2]))
        b = 1 - a
        side = 1 if c[a] < 0 else -1
        center = c[a] + side * d[a] / 2
        cells = []
        for p in parts:
            v = side * (p[:, a] - center)
            ok = (
                (abs(p[:, b] - c[b]) < d[b] / 2 - 0.06)
                & (abs(p[:, 2] - c[2]) < d[2] / 2 - 0.06)
                & (abs(v) < 0.20)
            )
            keys = np.floor(p[ok][:, [b, 2]] * 10).astype(int)
            values = v[ok]
            from collections import defaultdict

            bins = defaultdict(list)
            for k, x in zip(keys.tolist(), values):
                bins[tuple(k)].append(x)
            cells.append({k: np.median(w) for k, w in bins.items() if len(w) >= 4})
        common = list(set(cells[0]) & set(cells[1]))
        row = dict(
            guid=el["id"],
            common=len(common),
            median1_mm=None,
            median2_mm=None,
            repeat_mae_mm=None,
            status="insufficient",
        )
        if len(common) >= 15:
            z = np.array([[r[k] for k in common] for r in cells]) * 1000
            m = np.median(z, axis=1)
            dif = np.abs(z[0] - z[1]).mean()
            row.update(
                median1_mm=m[0],
                median2_mm=m[1],
                repeat_mae_mm=dif,
                status="disagree"
                if dif > 40
                else "candidate"
                if m[0] * m[1] > 0 and min(abs(m)) > 30
                else "within_screen",
            )
        rows.append(row)
    return rows


def audit(kit, dest):
    dest.mkdir(exist_ok=True, parents=True)
    G = json.load(open(kit / "run3/registration.json"))
    H = np.array(G["reference_to_bim"])
    parts = []
    colors = []
    cleaned = []
    stats = []
    for f, T in zip(
        sorted((kit / "case").glob("*.ply")), [H @ G["part1_to_part2"], H], strict=True
    ):
        v = PlyData.read(f)["vertex"]
        p = np.stack([v[k] for k in "xyz"], 1) @ T[:3, :3].T + T[:3, 3]
        colors.append(np.stack([v[k] for k in ["red", "green", "blue"]], 1))
        t = time.monotonic()
        q = smooth(p)
        delta = np.linalg.norm(q - p, axis=1)
        assert delta.max() <= 0.00500001
        stats.append(
            dict(
                count=len(p),
                changed=int(sum(delta > 1e-8)),
                mean_mm=float(delta.mean() * 1000),
                max_mm=float(delta.max() * 1000),
                seconds=time.monotonic() - t,
            )
        )
        parts.append(p)
        cleaned.append(q)
        print(stats[-1], flush=True)
    x = np.vstack(cleaned)
    a = np.empty(
        len(x),
        dtype=[(k, "f4") for k in "xyz"]
        + [(k, "u1") for k in ["red", "green", "blue"]],
    )
    for k, w in zip(a.dtype.names, [*x.T, *np.vstack(colors).T]):
        a[k] = w
    PlyData([PlyElement.describe(a, "vertex")]).write(dest / "R8_local.ply")
    rows = signed(parts, json.load(open(kit / "case/solids.json")))
    with open(dest / "walls.csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    spec = json.load(open(kit / "robust.json"))
    samples = np.load(kit / "samples.npz")
    ev = json.load(open(kit / "desc90/evaluation.json"))
    masks = {f.name[:-4]: cv2.imread(str(f), 0) for f in (kit / "desc90").glob("*.png")}
    weights = {
        r["activity_id"]: float(r["activity_weight"])
        for r in csv.DictReader(open(kit / "case/schedule.csv", encoding="utf-8-sig"))
    }
    scores = {}
    for name, p in [
        ("before", np.vstack(parts)),
        ("after", x),
        ("shift50mm", x + [0.05, 0, 0]),
        ("scale103", x * 1.03),
    ]:
        tree = cKDTree(p)
        for g, o in spec["elements"].items():
            assert len(samples[g]) == len(o["area"])
            o["distance_m"] = tree.query(samples[g])[0].tolist()
        out = dest / name
        out.mkdir(exist_ok=True)
        scores[name] = export(out, spec, masks, ev["labels"], weights)["weighted"]
        print(name, scores[name], flush=True)
    (dest / "effect.json").write_text(
        json.dumps(
            dict(
                stats=stats,
                evidence=scores,
                scope="fixed visibility, nearest-distance sensitivity only",
            )
        )
    )


if __name__ == "__main__":
    audit(Path("kit"), Path("out/geometry"))
