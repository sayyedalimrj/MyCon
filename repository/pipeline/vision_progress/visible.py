"""Generate occlusion-tested observations on registered design samples in metres."""

import cv2
import numpy as np
from scipy.spatial import cKDTree


def visible(xyz, objects, cameras, tolerance=0.13, depth_filter="median"):
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("cloud shape")
    tree = cKDTree(xyz)
    spec = dict(elements={}, links=[])
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("depth tolerance")
    for g, b in objects.items():
        pts = np.asarray(b["samples"])
        area = np.asarray(b["area"])
        if (
            pts.shape != (len(area), 3)
            or not len(pts)
            or not np.isfinite(area).all()
            or np.any(area <= 0)
        ):
            raise ValueError("sample areas")
        spec["elements"][g] = dict(
            activity=b["activity"],
            material=b["material"],
            area=area.tolist(),
            distance_m=tree.query(pts)[0].tolist(),
        )
    for c in cameras:
        P = np.asarray(c["P"], float)
        if P.shape != (3, 4) or not np.isfinite(P).all():
            raise ValueError("projection")
        if np.linalg.norm(P[2, :3]) < 1e-10:
            raise ValueError("invalid depth axis")
        P = P / np.linalg.norm(P[2, :3])
        center = np.linalg.solve(P[:, :3], -P[:, 3])
        w, h = c["size"]

        def project(x):
            q = x @ P[:, :3].T + P[:, 3]
            return q[:, :2] / np.maximum(q[:, 2:], 1e-8), q[:, 2]

        depth = np.full((h, w), np.inf, "f")
        for start in range(0, len(xyz), 200000):
            uv, z = project(xyz[start : start + 200000])
            ok = (z > 0.10) & (uv >= 0).all(1) & (uv < [w, h]).all(1)
            x, y = uv[ok].astype(int).T
            np.minimum.at(depth, (y, x), z[ok])
        if depth_filter == "min":
            depth = cv2.erode(depth, np.ones((7, 7), np.uint8))
        elif depth_filter == "median":
            # Fill gaps no larger than one pixel, suppress isolated foreground hits.
            depth = cv2.medianBlur(cv2.erode(depth, np.ones((3, 3), np.uint8)), 5)
        else:
            raise ValueError("depth_filter")
        for g, b in objects.items():
            pts = np.asarray(b["samples"])
            uv, z = project(pts)
            ok = (z > 0.18) & (uv >= 4).all(1) & (uv < [w - 4, h - 4]).all(1)
            if "normals" in b:
                n = np.asarray(b["normals"])
                if n.shape != pts.shape or not np.isfinite(n).all():
                    raise ValueError("normals")
                ok &= ((center - pts) * n).sum(1) > 0
            ix = np.flatnonzero(ok)
            x, y = uv[ix].astype(int).T
            ix = ix[np.abs(depth[y, x] - z[ix]) <= tolerance]
            if len(ix):
                spec["links"].append(
                    dict(
                        guid=g,
                        idx=ix.tolist(),
                        uv=uv[ix].astype(int).tolist(),
                        file=g + "_" + c["image"],
                        **{k: c[k] for k in ("image", "frame", "sha256")},
                    )
                )
    return spec
