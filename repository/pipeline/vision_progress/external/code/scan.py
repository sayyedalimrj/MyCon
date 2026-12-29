"""From the full aligned raw scene to label-blind component support features."""

import tempfile, shutil, io, sys, zipfile, json, csv
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from plyfile import PlyData

MM = [10, 20, 30, 40, 50, 75, 100]


def table(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def samples(z, root):
    geo = []
    for n in sorted(
        k
        for k in z.namelist()
        if k.startswith(root + "/models/components/") and k.endswith(".obj")
    ):
        mesh = trimesh.load(io.BytesIO(z.read(n)), file_type="obj", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or mesh.area <= 0:
            raise ValueError(n)
        tag = Path(n).stem
        cl, g = tag.split("_", 1)
        p, _ = trimesh.sample.sample_surface(mesh, 4096, seed=2027)
        geo.append(
            (
                dict(
                    key=tag,
                    guid=g,
                    category=cl,
                    area=float(mesh.area),
                    bounds=mesh.bounds.tolist(),
                ),
                p,
            )
        )
    if not geo or len({d["guid"] for d, p in geo}) != len(geo):
        raise ValueError("component IDs")
    return geo


def points(z, n):
    with tempfile.TemporaryFile() as f, z.open(n) as h:
        shutil.copyfileobj(h, f, 2**21)
        f.seek(0)
        v = PlyData.read(f)["vertex"]
        return np.stack([v[k] for k in "xyz"], axis=1)


def voxel_indices(xyz):
    keys = np.zeros(len(xyz), dtype=np.int64)
    for v in xyz.T:
        u = np.floor(v * 100).astype(np.int64)
        if u.max() - u.min() >= 2**21:
            raise ValueError("extent")
        keys = keys * 2**21 + (u - u.min())
    return np.unique(keys, return_index=True)[1]


def support(xyz, geo):
    tree = cKDTree(xyz[voxel_indices(xyz)])
    rows = []
    for d, p in geo:
        dist, _ = tree.query(p, distance_upper_bound=0.101)
        rows.append(dict(**d, dist=[float(np.mean(dist <= t / 1000)) for t in MM]))
    return rows


def run(path, out, phases):
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for phase in phases:
            (root,) = [
                n[: -len("/models/components/")]
                for n in z.namelist()
                if n.endswith("/models/components/")
                and ("/phase_%02d/" % phase in n or "/uc_%02d_" % phase in n)
            ]
            geo = samples(z, root)
            b = np.asarray([d["bounds"] for d, _ in geo])
            lo, hi = b[:, 0].min(0) - 0.25, b[:, 1].max(0) + 0.25
            for meta in sorted(
                n
                for n in z.namelist()
                if n.startswith(root + "/scans/") and n.endswith("metadata.json")
            ):
                m = json.loads(z.read(meta))
                name = m["scene_id"]
                n = str(Path(meta).parent / m["scan_information"]["filename_scene"])
                if n not in z.namelist():
                    (n,) = [
                        a
                        for a in z.namelist()
                        if a.startswith(str(Path(meta).parent) + "/")
                        and a.endswith(".ply")
                        and "_scene_" in a
                    ]
                pts = points(z, n)
                xyz = pts[((pts >= lo) & (pts <= hi)).all(1)]
                print(name, len(pts), len(xyz), flush=True)
                rows = support(xyz, geo)
                subset = xyz[
                    np.random.default_rng(42).choice(
                        len(xyz), min(len(xyz), 12000), replace=False
                    )
                ]
                np.save(out / (name + ".npy"), subset)
                (out / (name + ".json")).write_text(
                    json.dumps(
                        dict(
                            scene=name,
                            phase=phase,
                            source=n,
                            points=len(pts),
                            cropped=len(xyz),
                            method=m["scan_information"].get("acquisition_method", n),
                            rows=rows,
                        )
                    )
                )
                del pts, xyz


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), list(map(int, sys.argv[3:])) or [1, 2, 3])
