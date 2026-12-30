"""Score frozen reconstruction outputs. Reference pose prefix is used only for similarity."""

import numpy as np, cv2 as cv, csv, json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import pdist
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp


def fit(x, y):
    a = x - x.mean(0)
    b = y - y.mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    if s[1] < s[0] * 1e-5 or s[0] <= 0:
        raise ValueError("degenerate control centres")
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T))])
    R = (v.T * d) @ u.T
    scale = (d @ s) / (a * a).sum()
    return scale, R, y.mean(0) - scale * R @ x.mean(0)


def grid(x, size=0.02):
    return np.unique(np.floor(x / size).astype("i"), axis=0) * size + size / 2


def surface(x, y):
    if len(x) == 0 or len(y) == 0:
        raise ValueError("no samples")
    x, y = grid(x), grid(y)
    e = cKDTree(y).query(x)[0]
    g = cKDTree(x).query(y)[0]
    p = (e <= 0.05).mean()
    r = (g <= 0.05).mean()
    return dict(
        n=len(x),
        gt=len(y),
        precision=p,
        recall=r,
        f1=2 * p * r / max(p + r, 1e-12),
        mae_m=e.mean(),
        rmse_m=np.sqrt(np.mean(e**2)),
        reverse_mae_m=g.mean(),
        reverse_rmse_m=np.sqrt(np.mean(g**2)),
        density_ratio=len(x) / len(y),
    )


def rays(K, h, w):
    uv = np.indices((h, w))[::-1].reshape(2, -1)
    return np.linalg.inv(K) @ np.vstack([uv, np.ones(h * w)])


def backproject(k, e, d, mask):
    pts = rays(k, *d.shape)[:, mask.ravel()] * d[mask]
    return (pts - e[:, 3:4]).T @ e[:, :3]


def align(a, ref, n):
    ids = a["ids"]
    E = a["E"]
    C = -np.einsum("nji,nj->ni", E[:, :, :3], E[:, :, 3])
    ok = ids < n
    if ok.sum() < 3 or (~ok).sum() < 1:
        raise ValueError("incomplete calibration or test")
    s, R, t = fit(C[ok], ref[ids[ok]])
    return s, R, t, C, ok


def tum(a, meta, folder):
    ts = np.array([float(Path(f).stem) for f in meta["frames"]])
    gt = np.loadtxt(folder / "groundtruth.txt")
    ref = interp1d(gt[:, 0], gt[:, 1:4], axis=0)(ts)
    rotations = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(ts).as_matrix()
    s, R, t, C, ok = align(a, ref, 6)
    ids = a["ids"]
    E = a["E"]
    D = a["D"]
    K = a["K"]
    M = a["mask"]
    h, w = D.shape[-2:]
    uv = np.indices((h, w))[::-1].reshape(2, -1).T
    src = (uv + 0.5) * [640 / w, 480 / h] - 0.5
    ray = cv.undistortPoints(
        src.reshape(-1, 1, 2),
        np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0, 0, 1.0]]),
        np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633]),
    ).reshape(-1, 2)
    ray = np.column_stack([ray, np.ones(len(ray))])
    px, py = np.rint(src).astype(int).T
    dep = sorted((folder / "depth").glob("*.png"))
    dt = np.array([float(f.stem) for f in dep])
    target = []
    dev = []
    xyz = []
    pix = 0
    valid_ids = []
    gaps = []
    for i in range(6, len(ts)):
        j = np.argmin(abs(dt - ts[i]))
        if abs(dt[j] - ts[i]) > 0.035:
            continue
        gaps.append(abs(dt[j] - ts[i]))
        z = cv.imread(str(dep[j]), -1)[py, px].astype(float) / 5000
        use = (z >= 0.3) & (z <= 5)
        target.append((ray[use] * z[use, None]) @ rotations[i].T + ref[i])
        pix += int(use.sum())
        if i not in ids:
            continue
        q = list(ids).index(i)
        valid_ids.append(q)
        keep = M[q].ravel() & use
        dev.extend((D[q].ravel()[keep] * s - z[keep]).tolist())
        xyz.append(backproject(K[q], E[q], D[q], keep.reshape(h, w)))
    if not dev:
        raise ValueError("no jointly valid test depth")
    gtxyz = np.vstack(target)
    pred = s * np.vstack(xyz) @ R.T + t
    e = np.asarray(dev)
    row = surface(pred, gtxyz)
    row.update(
        scale=s,
        depth_mae_m=abs(e).mean(),
        depth_rmse_m=np.sqrt(np.mean(e**2)),
        valid_px=len(dev),
        ref_px=pix,
        coverage_px=len(dev) / pix,
        dt_max_s=max(gaps),
        fit_count=int(ok.sum()),
        test_count=len(valid_ids),
    )
    tests = ids[~ok]
    z = pdist(ref[tests])
    u = pdist(C[~ok])
    if len(z):
        pairs = np.array([(0, 3), (1, 4), (2, 5)])
        lengths = [
            np.linalg.norm(ref[l] - ref[r])
            / np.linalg.norm(C[list(ids).index(l)] - C[list(ids).index(r)])
            for l, r in pairs
            if l in ids and r in ids
        ]
        if len(lengths) == 3:
            # Three disjoint control spans; test pairs contain none of their endpoints.
            v = np.array(lengths)
            m = np.median(v)
            kept = v[abs(v / m - 1) <= 0.03]
            for k, f in [
                ("single", v[0]),
                ("average", v.mean()),
                ("gated", np.median(kept) if len(kept) > 1 else None),
                ("sim3", s),
            ]:
                if f is not None:
                    row[k + "_mae_m"] = float(np.mean(abs(f * u - z)))
                    row[k + "_rmse_m"] = float(np.sqrt(np.mean((f * u - z) ** 2)))
            row["ratios"] = json.dumps(v.tolist())
    return row, pred, gtxyz


def score(out):
    allrows = []
    for f in sorted(out.glob("*.json")):
        d = json.loads(f.read_text())
        name = d["scene"]
        stem = f.stem
        if name == "pipes":
            continue
        row = {
            k: d[k]
            for k in ("scene", "start", "engine", "elapsed", "peak_mib", "registered")
        }
        row["split"] = "dev" if name == "desk" else "external"
        other = f.with_name(
            stem.rsplit("_", 1)[0]
            + ("_da3.json" if d["engine"] == "sfm" else "_sfm.json")
        )
        if other.exists():
            assert d["hashes"] == json.loads(other.read_text())["hashes"]
        try:
            if not d["registered"]:
                raise ValueError("no model")
            info, x, y = tum(
                np.load(f.with_suffix(".npz")),
                d,
                Path("desk") if name == "desk" else Path("data") / name,
            )
            np.savez_compressed(
                out / (stem + "_surface.npz"),
                points=grid(x).astype("f"),
                reference=grid(y).astype("f"),
            )
            row.update(info, status="ok")
        except ValueError as ex:
            row.update(status=str(ex))
        allrows.append(row)
    with (out / "scores.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, dict.fromkeys(k for r in allrows for k in r))
        w.writeheader()
        w.writerows(allrows)
    for r in allrows:
        print(
            r["scene"],
            r["start"],
            r["engine"],
            r["registered"],
            r["status"],
            *[
                round(r.get(k, 0), 3)
                for k in ["mae_m", "rmse_m", "recall", "depth_mae_m", "coverage_px"]
            ],
        )


if __name__ == "__main__":
    score(Path("out/dense"))
