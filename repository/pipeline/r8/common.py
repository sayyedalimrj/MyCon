from plyfile import PlyData, PlyElement
import numpy as np, cv2, json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import os

root = Path(os.environ["R8_CASE"])
out = Path.cwd()


def read(i):
    a = PlyData.read(str(root / f"Room13_Clean_0{i}_m.ply"))["vertex"]
    if len(a) < 10000:
        raise ValueError("Too few points")
    return tuple(
        np.stack([a[n] for n in names], 1)
        for names in ("xyz", ["red", "green", "blue"])
    )


def save(f, p, c):
    a = np.empty(
        len(p),
        dtype=[(k, "f4") for k in "xyz"]
        + [(k, "u1") for k in ["red", "green", "blue"]],
    )
    for n, v in zip(a.dtype.names, [*p.T, *c.T]):
        a[n] = v
    PlyData(
        [PlyElement.describe(a, "vertex")],
        text=False,
        byte_order="<",
        comments=["R8 DXF scale estimate, not survey validated", f],
    ).write(str(out / f))
