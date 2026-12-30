"""Blind selection among pre-indexed metric footprints, with gravity known.
The only study-specific code is benchmark() loading previously cropped registered examples."""

import csv, json, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree, ConvexHull


def rot(t):
    a = np.deg2rad(t)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def envelope(x):
    lo, hi = np.percentile(x, [0.5, 99.5], axis=0)
    return (lo + hi) / 2, hi - lo


def wall_angle(x):
    # Minimum area bounding rectangle, prior only on gravity.
    q = x[ConvexHull(x[:, :2]).vertices, :2]
    d = np.diff(q, axis=0)
    candidates = np.rad2deg(-np.arctan2(d[:, 1], d[:, 0])) % 90
    return min(candidates, key=lambda t: np.prod(np.ptp(q @ rot(t)[:2, :2].T, axis=0)))


def build(parts):
    rng = np.random.default_rng(411)
    design = []
    vertical = []
    for v in parts:
        b = np.array(v["bounds"])
        l = b[1] - b[0]
        P = rng.uniform(size=(min(900, max(50, int(v["area"] * 28))), 3))
        a = rng.choice(3, len(P), p=(1 / (l + 0.005)) / np.sum(1 / (l + 0.005)))
        P[np.arange(len(P)), a] = rng.integers(0, 2, len(P))
        design.extend(b[0] + l * P)
        if "column" in v["key"].lower() or l[2] > max(l[:2]) * 2.5:
            vertical.extend(b[0] + l * P)
    bounds = np.array([v["bounds"] for v in parts])
    lo = bounds[:, 0].min(0)
    hi = bounds[:, 1].max(0)
    return (
        (lo + hi) / 2,
        hi - lo,
        cKDTree(design),
        cKDTree(vertical) if vertical else None,
    )


def register(q, models):
    started = time.perf_counter()
    a = wall_angle(q)
    # Independent extraction of slender upright structures from the scan.
    _, I = cKDTree(q).query(q, k=18)
    u = q[I]
    u -= u.mean(1, keepdims=True)
    e, v = np.linalg.eigh(u.transpose(0, 2, 1) @ u)
    upright = (abs(v[:, 2, 2]) > 0.88) & (e[:, 2] > e[:, 1] * 2.0)
    hypotheses = []
    for step in range(4):
        angle = a + step * 90
        R = rot(angle)
        p = q @ R.T
        center, size = envelope(p)
        for key, (c, l, tree, vt) in models.items():
            t = c - center
            t[2] = c[2] - l[2] / 2 - np.percentile(p[:, 2], 1)
            mismatch = np.mean(abs(np.log(size[:2] / l[:2])))
            x = p + t
            for _ in range(4):
                d, i = tree.query(x)
                use = d <= np.percentile(d, 65)
                diff = np.median(tree.data[i[use]] - x[use], 0).clip(-0.06, 0.06)
                t += diff
                x += diff
            d = tree.query(x)[0]
            cost = mismatch + np.minimum(d, 0.5).mean()
            cue = 0
            if upright.sum() >= 20 and vt is not None:
                cue = 0.24 * (vt.query(x[upright])[0] < 0.30).mean()
            hypotheses.append((key, angle, R, t, cost, cost - cue))
    elapsed = time.perf_counter() - started
    return [min(hypotheses, key=lambda z: z[k]) for k in (4, 5)], elapsed


def benchmark():
    Path("out").mkdir(exist_ok=True)
    root = Path("r3")
    config = [
        ("ref", "fast", 7, [4, 5, 6, 7]),
        ("uc1", "uc", 7, [4, 5, 6, 7]),
        ("uc2", "uc", 15, [11, 12, 13, 14, 15]),
        ("uc3", "uc", 19, [16, 17, 18, 19]),
    ]
    models = {}
    for key, folder, num, _ in config:
        data = json.loads((root / folder / f"scene_{num:03d}.json").read_text())
        models[key] = build(data["rows"])
    rng = np.random.default_rng(883)
    rows = []
    for key, folder, num, ids in config:
        for i in ids:
            source = np.load(root / folder / f"scene_{i:03d}.npy").astype(float)
            source = source[rng.permutation(len(source))]
            angle = rng.uniform(-180, 180)
            shift = rng.uniform(-8, 8, 3)
            x = source @ rot(angle).T + shift
            outcomes, sec = register(x[:6000], models)
            for method, h in zip(["geometry", "uprights"], outcomes):
                name, yaw, R, t, g, s = h
                err = np.linalg.norm(x[6000:] @ R.T + t - source[6000:], axis=1)
                rmse = float(np.sqrt((err**2).mean()))
                rows.append(
                    dict(
                        group=key,
                        scene=i,
                        method=method,
                        selected=name,
                        correct=int(key == name),
                        yaw_error=abs((angle + yaw + 180) % 360 - 180),
                        rmse_m=rmse,
                        mae_m=err.mean(),
                        success=int(key == name and rmse <= 0.20),
                        elapsed_joint_s=sec,
                        heldout=len(err),
                    )
                )
    with open("out/location.csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    benchmark()
