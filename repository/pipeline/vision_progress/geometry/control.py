"""Column convention Y = scale*R*X + offset. Arrays of points are rows."""

import itertools, json
from pathlib import Path
import numpy as np


def fit(x, y, scale=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[1] != 3
        or len(x) < 3
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("need finite xyz triples")
    a = x - x.mean(0)
    b = y - y.mean(0)
    u, s, v = np.linalg.svd(a.T @ b)
    if s[0] <= 0 or s[1] < s[0] * 1e-4:
        raise ValueError("collinear or ill-conditioned")
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T))])
    R = (v.T * d) @ u.T
    if scale is None:
        scale = float(d @ s / (a * a).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid scale")
    return scale, R, y.mean(0) - scale * R @ x.mean(0)


def apply(x, m):
    s, r, t = m
    return s * np.asarray(x) @ r.T + t


def distances(lengths, limit=0.03):
    """Multiple measured baselines. Do not mix in check lengths."""
    pairs = np.asarray(lengths, float)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not (np.isfinite(pairs) & (pairs > 0)).all()
    ):
        raise ValueError("expected [scan distance, measured metres]")
    s = pairs[:, 1] / pairs[:, 0]
    mid = np.median(s)
    keep = abs(s / mid - 1) <= limit
    if keep.sum() < 2 or 2 * keep.sum() <= len(s):
        raise ValueError("no scale consensus")
    q = s[keep]
    return dict(
        scale=float(np.median(q)),
        range=[float(q.min()), float(q.max())],
        excluded=np.flatnonzero(~keep).tolist(),
    )


def robust(x, y, tol=0.05):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) != len(y) or len(x) < 3 or len(x) > 40:
        raise ValueError("3–40 paired controls required")
    best = None
    for ids in itertools.combinations(range(len(x)), 3):
        try:
            m = fit(x[list(ids)], y[list(ids)])
        except ValueError:
            continue
        err = np.linalg.norm(apply(x, m) - y, axis=1)
        mask = err <= tol
        score = (int(mask.sum()), -np.minimum(err, tol).sum())
        if best is None or score > best[0]:
            best = score, mask
    if not best or best[0][0] < max(3, len(x) // 2 + 1):
        raise ValueError("no registration consensus")
    ok = best[1]
    m = fit(x[ok], y[ok])
    if np.max(np.linalg.norm(apply(x[ok], m) - y[ok], axis=1)) > tol:
        raise ValueError("unstable inliers")
    return m, ok


def survey(events, project, crs, checks, tol=0.05):
    """Use trusted surveyed ARCore QR centres with PRE-designated blind checks."""
    groups = {}
    targets = {}
    checks = set(checks)
    for e in events:
        if (
            e.get("project") != project
            or e.get("crs") != crs
            or not e.get("valid_mycon_anchor")
            or not (0 <= e.get("marker_reprojection_error_px", 999) <= 2)
        ):
            continue
        p = e.get("marker_pose_arcore_tx_ty_tz_qx_qy_qz_qw")
        if not p:
            continue
        k = e["anchor"]
        t = e["anchor_xyz_m"]
        if k in targets and t != targets[k]:
            raise ValueError("anchor reused with different coordinates")
        targets[k] = t
        groups.setdefault(k, []).append(p[:3])
    centres = {
        k: np.median(v, 0)
        for k, v in groups.items()
        if len(v) >= 3
        and np.percentile(np.linalg.norm(v - np.median(v, 0), axis=1), 80) <= tol
    }
    train = sorted(set(centres) - checks)
    if not checks or checks - set(centres):
        raise ValueError("missing independent controls")
    m, ok = robust([centres[k] for k in train], [targets[k] for k in train], tol)
    errors = {
        k: float(np.linalg.norm(apply(centres[k], m) - targets[k]))
        for k in sorted(checks)
    }
    s, r, t = m
    return dict(
        scale=s,
        R=r.tolist(),
        offset=t.tolist(),
        fit_ids=list(np.array(train)[ok]),
        excluded=list(np.array(train)[~ok]),
        checks_m=errors,
        within_tolerance=max(errors.values()) <= tol
        and int(ok.sum()) >= 4
        and int(
            np.linalg.matrix_rank(
                np.diff(np.array([targets[k] for k in train])[ok], axis=0)
            )
        )
        == 3
        and len(checks) >= 2,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("project")
    p.add_argument("crs")
    p.add_argument("checks", nargs="+")
    a = p.parse_args()
    print(
        json.dumps(
            survey(
                (json.loads(v) for v in a.jsonl.read_text().splitlines() if v.strip()),
                a.project,
                a.crs,
                a.checks,
            ),
            indent=2,
            allow_nan=False,
        )
    )
