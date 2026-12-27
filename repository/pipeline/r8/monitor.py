"""Offline R8 Room 13 audit. All coordinates in the registered local metre frame."""

import csv, json, hashlib, argparse, math, re
from pathlib import Path
from datetime import date, timedelta
import xml.etree.ElementTree as ET
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def need(x, message):
    if not x:
        raise ValueError(message)


def schedule(root):
    tasks = {}
    for t in ET.parse(root / "Room13_R3.xml").findall(".//{*}Task"):
        fields = {
            a.findtext("{*}FieldID"): a.findtext("{*}Value")
            for a in t.findall("{*}ExtendedAttribute")
        }
        key = fields["188743731"]
        need(key not in tasks, "duplicate MSP ID")
        tasks[key] = (t, fields)
    plans = rows(root / "schedule.csv")
    need(
        len(plans) == len(tasks) == len({r["activity_id"] for r in plans}),
        "task mismatch",
    )
    uids = {t.findtext("{*}UID"): k for k, (t, _) in tasks.items()}
    for r in plans:
        k = r["activity_id"]
        t, f = tasks[k]
        end = date.fromisoformat(r["planned_finish_iso"]) - timedelta(days=1)
        pred = {
            uids[a.findtext("{*}PredecessorUID")]
            for a in t.findall("{*}PredecessorLink")
        }
        need(
            f["188743734"] == r["wbs_code"]
            and float(f["188743767"]) == float(r["activity_weight"]) > 0
            and t.findtext("{*}Start")[:10] == r["planned_start_iso"]
            and t.findtext("{*}Finish")[:10] == str(end)
            and pred == set(filter(None, r["predecessors"].split(","))),
            k + " MSP mismatch",
        )
        r["finish_inclusive"] = str(end)
    need(math.isclose(sum(float(r["activity_weight"]) for r in plans), 100), "weights")
    return plans


def face(b):
    # Sample one principal face per box, directed toward room centre.
    c = np.array(b["center"], float)
    s = np.array(b["size"], float)
    need(np.all(s > 0), "box size")
    axis = int(s.argmin())
    if b["material"] in ("Block", "Plaster"):
        axis = int(s[:2].argmin())
    c[axis] += s[axis] * 0.5 * (1 if c[axis] < [1.45, 2.0525, 1.6][axis] else -1)
    a, d = [i for i in range(3) if i != axis]
    n, m = np.ceil(s[[a, d]] / 0.05).astype(int)
    u, v = np.indices((n, m)).reshape(2, -1)
    pts = np.tile(c, (n * m, 1))
    pts[:, a] += ((u + 0.5) / n - 0.5) * s[a]
    pts[:, d] += ((v + 0.5) / m - 0.5) * s[d]
    return pts, s[a] * s[d] / len(pts)


def coverage(ds, weights):
    d = ds.min(axis=0)

    def pct(x):
        return round(100 * float(np.average(x, weights=weights)), 2)

    return {
        **{f"near_{mm}mm_pct": pct(d <= mm / 1000) for mm in [50, 100, 150]},
        "both_100mm_pct": pct(ds.max(axis=0) <= 0.10),
    }


def run(root, out, prepared=False):
    plans = schedule(root)
    mapping = rows(root / "mapping.csv")
    boxes = json.loads((root / "solids.json").read_text())
    ids = {r["ifc_global_id"] for r in mapping}
    ifc = set(
        re.findall(
            r"=IFC[A-Z0-9]+\('([A-Za-z0-9_$]{22})'",
            (root / "Room13_DXF.ifc").read_text(),
        )
    )
    need(
        len(mapping) == len(ids) and ids == {b["id"] for b in boxes} and ids <= ifc,
        "IFC mismatch",
    )
    need(
        {r["activity_id"] for r in mapping} == {r["activity_id"] for r in plans},
        "activity mismatch",
    )
    cloud = (out if prepared else root) / "Room13_R8_Merged_m.ply"
    need(
        prepared
        or hashlib.sha256(cloud.read_bytes()).hexdigest()
        == "8e0f59f1a3902c9d5d540e68ec3aad9eca72671fb069ccf35e513b4ff6eae4b3",
        "Use the original R8 merge, never the projected display cloud",
    )
    v = PlyData.read(str(cloud))["vertex"]
    p = np.stack([v[k] for k in "xyz"], 1)
    split = (
        json.loads((out / "registration.json").read_text())["split"]
        if prepared
        else 1759713
    )
    trees = [cKDTree(a) for a in (p[:split], p[split:])]
    raw_trees = trees
    if prepared:
        cloud = out / "Room13_R8_Clean_m.ply"
        q = PlyData.read(str(cloud))["vertex"]
        xyz = np.stack([q[k] for k in "xyz"], 1)
        ix = np.load(out / "merged_index.npy")
        need(
            len(ix) == len(xyz) and ix.min() >= 0 and ix.max() < len(p),
            "invalid provenance",
        )
        need(
            np.max(np.linalg.norm(xyz - p[ix], axis=1)) <= 0.26001,
            "display displacement exceeds limit",
        )
        trees = [cKDTree(xyz[m]) for m in (ix < split, ix >= split)]
        need(all(t.n > 0 for t in trees), "missing source after fit")
    elements = []
    summary = []
    maps = []
    for r in plans:
        key = r["activity_id"]
        alls = []
        raws = []
        ww = []
        for link in mapping:
            if link["activity_id"] != key:
                continue
            guid = link["ifc_global_id"]
            bb = [b for b in boxes if b["id"] == guid]
            samples = []
            weights = []
            for b in bb:
                q, w = face(b)
                samples.extend(q)
                weights.extend([w] * len(q))
            ds = np.array([tree.query(samples)[0] for tree in trees])
            rawds = np.array([tree.query(samples)[0] for tree in raw_trees])
            raws.append(rawds)
            elements.append(
                dict(
                    **link,
                    material_design=bb[0]["material"],
                    samples=len(samples),
                    raw_100mm_pct=coverage(rawds, weights)["near_100mm_pct"],
                    **coverage(ds, weights),
                )
            )
            alls.append(ds)
            ww.extend(weights)
            if key in ["A06", "A07", "A08", "A09"]:
                for q, val in zip(samples, ds.T):
                    maps.append([key, *np.round(q, 4).tolist(), int(sum(val <= 0.10))])
        summary.append(
            dict(
                activity_id=key,
                name=r["activity_name"],
                wbs=r["wbs_code"],
                start=r["planned_start_iso"],
                finish=r["finish_inclusive"],
                weight=float(r["activity_weight"]),
                **coverage(np.hstack(alls), ww),
                raw_100mm_pct=coverage(np.hstack(raws), ww)["near_100mm_pct"],
                verified_pct="",
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "activities.csv", summary)
    write(out / "elements.csv", elements)
    dashboard(out, summary, elements, maps, {}, prepared)
    return summary, elements, maps


def dashboard(out, summary, elements, maps, evidence, prepared):
    data = json.dumps(
        [summary, elements, maps, evidence, prepared], ensure_ascii=False
    ).replace("<", r"\u003c")
    (out / "Dashboard.html").write_text(
        Path(__file__)
        .with_name("dashboard.html")
        .read_text()
        .replace("/*DATA*/", data),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    a = parser.parse_args()
    run(a.case, a.out)
