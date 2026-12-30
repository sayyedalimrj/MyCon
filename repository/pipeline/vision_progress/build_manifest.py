"""Build a video projection manifest from a registered IFC and project task map."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def surface(vertices, faces, spacing, limit, seed=0):
    """Stratify over cumulative triangle area, including hidden faces."""
    if not 0 < spacing < np.inf or limit < 8:
        raise ValueError("Invalid sample spacing or cap")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    total = float(areas.sum())
    if not 0 < total < np.inf:
        raise ValueError("No measurable surface")
    n = min(limit, max(8, int(np.ceil(total / spacing**2))))
    rng = np.random.default_rng(seed)
    idx = np.searchsorted(
        np.cumsum(areas), (np.arange(n) + 0.5) * total / n, side="right"
    )
    u, v = rng.random((2, n, 1))
    u = np.sqrt(u)
    points = (1 - u) * a[idx] + u * ((1 - v) * b[idx] + v * c[idx])
    return points.tolist(), [total / n] * n


def build(ifc, mapping, cameras, spacing=0.05, limit=20000):
    import ifcopenshell
    import ifcopenshell.geom as geom
    from ifcopenshell.util.element import get_materials

    model = ifcopenshell.open(str(ifc))
    settings = geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    result = {"elements": [], "cameras": json.loads(cameras.read_text())["cameras"]}
    frames = set()
    for cam in result["cameras"]:
        p = np.asarray(cam["P"], float)
        i = cam["frame"]
        if (
            type(i) is not int
            or i < 0
            or i in frames
            or p.shape != (3, 4)
            or not np.isfinite(p).all()
            or np.linalg.matrix_rank(p) < 3
        ):
            raise ValueError("Invalid projection or duplicate frame")
        if len(cam["size"]) != 2 or any(
            type(d) is not int or d <= 0 for d in cam["size"]
        ):
            raise ValueError("Expected positive pixel width and height")
        frames.add(i)
    seen = set()
    with mapping.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            gid = row["ifc_global_id"].strip()
            key = row["activity_id"].strip()
            weight = float(row["weight"])
            if not gid or gid in seen or not key or not 0 < weight < np.inf:
                raise ValueError(f"Invalid or duplicate mapping for {gid}")
            seen.add(gid)
            obj = model.by_guid(gid)
            material = (row.get("material") or "").strip()
            if not material:
                names = {m.Name for m in get_materials(obj) if m.Name}
                material = next(iter(names)) if len(names) == 1 else "unknown"
            shape = geom.create_shape(settings, obj)
            verts = np.asarray(shape.geometry.verts).reshape(-1, 3)
            faces = np.asarray(shape.geometry.faces, dtype=int).reshape(-1, 3)
            samples, area = surface(verts, faces, spacing, limit)
            result["elements"].append(
                dict(
                    guid=gid,
                    activity=key,
                    weight=weight,
                    material=material,
                    samples=samples,
                    area=area,
                )
            )
    if not frames or not seen:
        raise ValueError("Missing cameras or IFC mapping")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ifc", "mapping", "cameras", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--spacing", default=0.05, type=float, help="metres")
    parser.add_argument("--limit", default=20000, type=int, help="per element")
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = build(**args)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(len(result["elements"]), "elements,", len(result["cameras"]), "cameras")
