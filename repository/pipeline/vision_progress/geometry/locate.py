"""Gravity aligned rectangular rooms. All candidate rooms use metres; local floor at z=0."""

import numpy as np, json, argparse
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from pathlib import Path
from control import distances


def load(file):
    from plyfile import PlyData

    v = PlyData.read(file)["vertex"]
    xyz = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(float)
    rgb = (
        np.column_stack([v[k] for k in ("red", "green", "blue")]).astype(float)
        if "red" in v.data.dtype.names
        else np.zeros_like(xyz)
    )
    r, g, b = rgb.T
    valid = np.isfinite(xyz).all(axis=1)
    mask = (r > 70) & (r > 1.45 * g) & (r > 1.35 * b) & valid
    return xyz[valid][:: max(1, int(valid.sum() / 55000))], xyz[mask][
        :: max(1, int(mask.sum() / 20000))
    ]


def rot(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def peaks(x):
    left, right = np.percentile(x, [0.1, 99.9])
    if right - left > 150 or right - left < 0.1:
        raise ValueError("check units and gravity")
    h, e = np.histogram(x, np.arange(left - 0.25, right + 0.27, 0.02))
    h = gaussian_filter1d(h.astype(float), 2)
    idx = find_peaks(h, distance=14)[0]
    return [
        (float(e[i] + 0.01), float(h[i])) for i in sorted(idx, key=lambda i: -h[i])[:5]
    ]


def yaw(x):
    # Search one quarter turn, then enumerate the four right-handed frame assignments.
    def score(a):
        t = x @ rot(a).T
        return sum(sum(y * y for _, y in peaks(v)[:2]) for v in t[:, :2].T)

    q = max(range(0, 90, 3), key=score)
    return max(np.arange(q - 3, q + 3.01, 0.5), key=score)


def posts(red):
    if len(red) < 50:
        return np.empty((0, 2))
    # Require height coverage and repeated support, not colour alone.
    tree = cKDTree(red[:, :2])
    candidates = red[:: max(1, len(red) // 400), :2]
    votes = tree.query_ball_point(candidates, 0.13, return_length=True)
    out = []
    for j in np.argsort(-votes):
        if votes[j] < max(20, len(red) * 0.015):
            break
        p = candidates[j]
        if any(np.linalg.norm(p - v) < 0.35 for v in out):
            continue
        a = red[tree.query_ball_point(p, 0.13)]
        if (
            np.ptp(np.percentile(a[:, 2], [5, 95])) >= 0.8
            and len(np.unique(np.floor(a[:, 2] / 0.15))) >= 6
        ):
            out.append(np.median(a[:, :2], 0))
    return np.array(out).reshape(-1, 2)


def locate(x, red, rooms, scale=1.0, colour=True):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid metric scale")
    if not rooms or len({o["id"] for o in rooms}) != len(rooms):
        raise ValueError("unique room IDs required")
    for room in rooms:
        dims = np.asarray(room["size_m"], dtype=float)
        if (
            dims.shape != (3,)
            or not np.isfinite(dims).all()
            or min(dims) <= 0
            or not np.isfinite(np.array(room["steel_xy_m"], float)).all()
        ):
            raise ValueError("invalid room")
    a = x * scale
    q = yaw(a[::3])
    steel = posts(red * scale) if colour else np.empty((0, 2))
    floor = min(
        [v for v in peaks(a[:, 2]) if v[1] >= peaks(a[:, 2])[0][1] * 0.25],
        key=lambda v: v[0],
    )[0]
    ans = []
    for step in range(4):
        angle = q + 90 * step
        R = rot(angle)
        b = a @ R.T
        bars = steel @ R[:2, :2].T
        for room in rooms:
            dims = np.array(room["size_m"], float)
            ref = np.array(room["steel_xy_m"], float).reshape(-1, 2)
            shifts = []
            for width, v in zip(dims, b.T):
                if len(shifts) == 2:
                    break
                z = peaks(v)[:3]
                options = np.array([edge - pos for pos, h in z for edge in [0, width]])

                def cost(t):
                    u = v + t
                    return (
                        np.minimum(np.minimum(abs(u), abs(u - width)), 0.30).mean()
                        + np.minimum(np.maximum(-u, u - width).clip(0), 0.80).mean()
                    )

                shifts.append(min(options, key=cost))
            t = np.array([*shifts, -floor])
            p = b + t
            outside = np.maximum(-p, p - dims).clip(0)
            dist = np.minimum(abs(p), abs(p - dims)).min(1)
            wall = float(
                (
                    np.minimum(dist, 0.25)
                    + np.minimum(np.linalg.norm(outside, axis=1), 0.6)
                ).mean()
            )
            hits = 0
            bonus = 0.0
            if len(bars) and len(ref):
                from scipy.optimize import linear_sum_assignment

                A = np.linalg.norm((bars + t[:2])[:, None] - ref[None], axis=-1)
                i, j = linear_sum_assignment(np.minimum(A, 0.26))
                m = A[i, j]
                hits = int((m < 0.26).sum())
                bonus = float(np.maximum(0, 0.26 - m).sum() / len(ref) * 0.35)
            ans.append(
                dict(
                    room=room["id"],
                    angle=float(angle),
                    translation=t.tolist(),
                    R=R.tolist(),
                    scale=scale,
                    cost=wall - bonus,
                    wall_cost=wall,
                    red_matches=hits,
                    red_candidates=len(bars),
                )
            )
    ans.sort(key=lambda i: i["cost"])
    first = ans[0].copy()
    first["gap"] = ans[1]["cost"] - first["cost"]
    first["status"] = (
        "ambiguous"
        if first["gap"] < 0.015 or first["wall_cost"] > 0.18
        else "candidate"
    )
    first["runner_up"] = ans[1]
    return first


def apply_file(file, target, m):
    from plyfile import PlyData

    if Path(target).exists():
        raise FileExistsError(target)
    data = PlyData.read(file, mmap=False)
    v = data["vertex"]
    R = np.asarray(m["R"])
    for names in [("x", "y", "z"), ("nx", "ny", "nz")]:
        if not set(names) <= set(v.data.dtype.names):
            continue
        a = np.column_stack([v[k] for k in names]) @ R.T
        if names[0] == "x":
            a = a * m["scale"] + m["translation"]
        for key, val in zip(names, a.T):
            v[key] = val
    data.write(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cloud")
    p.add_argument("config")
    p.add_argument("--out")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    sc = distances(cfg["lengths"])
    xyz, rgb = load(a.cloud)
    runs = [locate(xyz, rgb, cfg["rooms"], s) for s in [sc["scale"], *sc["range"]]]
    best = runs[0].copy()
    best["scale_audit"] = sc
    checks = cfg.get("check_lengths", [])
    if any(len(q) != 2 or not np.isfinite(q).all() or min(q) <= 0 for q in checks):
        raise ValueError("invalid check")
    errors = [abs(l * sc["scale"] - d) for l, d in checks]
    best["check_errors_m"] = errors
    if (
        any(
            r["room"] != best["room"]
            or abs((r["angle"] - best["angle"] + 180) % 360 - 180) > 5
            or np.linalg.norm(
                np.array(r["translation"]) - np.array(best["translation"])
            )
            > 0.1
            or r["status"] != "candidate"
            for r in runs
        )
        or not errors
        or max(errors) > 0.05
    ):
        best["status"] = "review"
    print(json.dumps(best, indent=2))
    if a.out:
        if best["status"] != "candidate":
            raise ValueError(
                "ambiguous registration or missing/failed independent check; no PLY written"
            )
        apply_file(a.cloud, a.out, best)
