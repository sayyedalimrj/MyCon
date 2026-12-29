"""Pairwise RGB-D relative pose, no trajectory fit. Run on extracted Freiburg XYZ."""

from pathlib import Path
import cv2 as cv, numpy as np, sys, csv
from scipy.spatial.transform import Rotation

root = Path(sys.argv[1])
cv.setNumThreads(1)
cv.setRNGSeed(42)
K = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0, 0, 1.0]])
D = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def files(name):
    return np.loadtxt(root / name, dtype=str)


rgb = files("rgb.txt")
dep = files("depth.txt")
gt = files("groundtruth.txt").astype(float)
rt = rgb[:, 0].astype(float)
dt = dep[:, 0].astype(float)


def nearest(t, arr):
    return np.abs(arr - t).argmin()


def pose(i):
    p = np.eye(4)
    p[:3, :3] = Rotation.from_quat(gt[i, 4:]).as_matrix()
    p[:3, 3] = gt[i, 1:4]
    return p


def run(a, b):
    ta, tb = rt[a], rt[b]
    i = nearest(ta, dt)
    j = nearest(ta, gt[:, 0])
    k = nearest(tb, gt[:, 0])
    if max(abs(ta - dt[i]), abs(ta - gt[j, 0]), abs(tb - gt[k, 0])) > 0.025:
        return dict(reason="sync")
    x, y = [cv.imread(str(root / rgb[t, 1]), 0) for t in (a, b)]
    depth = cv.imread(str(root / dep[i, 1]), -1)
    q = cv.goodFeaturesToTrack(x, 1500, 0.01, 7, mask=(depth > 0).astype("uint8"))
    if q is None:
        return dict(reason="texture")

    def flow(x, y, q):
        return cv.calcOpticalFlowPyrLK(x, y, q, None, winSize=(23, 23), maxLevel=4)

    r, s, _ = flow(x, y, q)
    back, ok, _ = flow(y, x, r)
    mask = ((s * ok).ravel() > 0) & (np.linalg.norm(back - q, axis=2).ravel() < 1.0)
    if mask.sum() < 12:
        return dict(reason="tracks")
    q = q[mask]
    r = r[mask]
    z = depth[tuple(np.rint(q[:, 0, ::-1]).astype(int).T)] / 5000
    norm = cv.undistortPoints(q, K, D).reshape(-1, 2)
    xyz = np.c_[norm, np.ones(len(norm))] * z[:, None]
    valid, R, t, good = cv.solvePnPRansac(
        xyz,
        r,
        K,
        D,
        iterationsCount=200,
        reprojectionError=2.5,
        confidence=0.999,
        flags=cv.SOLVEPNP_EPNP,
    )
    if not valid or len(good) < 12:
        return dict(reason="pnp")
    ix = good.ravel()
    R, t = cv.solvePnPRefineLM(xyz[ix], r[ix], K, D, R, t)
    mat = np.linalg.inv(pose(k)) @ pose(j)
    return dict(
        reason="ok",
        interval_s=tb - ta,
        inliers=len(ix),
        translation_error_mm=1000 * np.linalg.norm(mat[:3, 3] - t.ravel()),
        rotation_error_deg=np.degrees(
            Rotation.from_matrix(mat[:3, :3].T @ cv.Rodrigues(R)[0]).magnitude()
        ),
    )


rows = []
for step in [0.5, 1.0]:
    ids = [nearest(t, rt) for t in np.arange(rt[0], rt[-1], step)]
    rec = [dict(step=step, start=a, end=b, **run(a, b)) for a, b in zip(ids, ids[1:])]
    rows.extend(rec)
    print(step, len(rec), sum(r["reason"] == "ok" for r in rec))
    for key in ["translation_error_mm", "rotation_error_deg"]:
        v = np.array([r[key] for r in rec if r["reason"] == "ok"])
        print(key, np.median(v), np.sqrt(np.mean(v**2)), np.percentile(v, 90))
with open("relative_pose.csv", "w") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "step",
            "start",
            "end",
            "reason",
            "interval_s",
            "inliers",
            "translation_error_mm",
            "rotation_error_deg",
        ],
    )
    w.writeheader()
    w.writerows(rows)
