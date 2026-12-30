"""Uniform similarity on paired anchors in the reference part frame."""

import numpy as np
from monitor import rows, need


def sim3(x, y, w):
    w = np.asarray(w, float)
    need(len(w) >= 3 and np.isfinite(w).all() and (w > 0).all(), "invalid weights")
    w = w / w.sum()
    a = w @ x
    b = w @ y
    X = x - a
    Y = y - b
    need(
        min(np.linalg.matrix_rank(X), np.linalg.matrix_rank(Y)) >= 2,
        "collinear control",
    )
    u, s, v = np.linalg.svd((Y * w[:, None]).T @ X)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    r = (u * d) @ v
    scale = (s @ d) / float(w @ (X * X).sum(1))
    need(scale > 0 and np.isfinite(scale), "invalid scale")
    h = np.eye(4)
    h[:3, :3] = scale * r
    h[:3, 3] = b - scale * r @ a
    return h


def apply(p, h):
    return p @ h[:3, :3].T + h[:3, 3]


def anchors(path):
    h = np.eye(4)
    if not path.is_file():
        return h, dict(control_pass=False, reason="DXF scale only")
    a = rows(path)
    need(len(set(r["anchor_id"] for r in a)) == len(a), "duplicate anchor")
    x, y = [
        np.array([[float(r[p + "_" + k]) for k in "xyz"] for r in a])
        for p in ["scan", "ifc"]
    ]
    need(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite controls")
    fit = np.array([r["role"] == "fit" for r in a], bool)
    need(
        all(r["role"] in ["fit", "check"] for r in a)
        and len(np.unique(x, axis=0)) == len(a)
        and len(np.unique(y, axis=0)) == len(a),
        "invalid or duplicate point",
    )
    h = sim3(x[fit], y[fit], [float(r["confidence"]) for r in a if r["role"] == "fit"])
    e = np.linalg.norm(apply(x, h) - y, axis=1)
    s = float(np.linalg.norm(h[0, :3]))
    passed = (
        (~fit).sum() >= 3
        and np.linalg.matrix_rank(x[~fit] - x[~fit].mean(0)) >= 2
        and 0.85 <= s <= 1.15
        and max(e) <= 0.08
    )
    return h, dict(
        control_pass=bool(passed),
        scale=s,
        residual_m={r["anchor_id"]: float(v) for r, v in zip(a, e)},
    )
