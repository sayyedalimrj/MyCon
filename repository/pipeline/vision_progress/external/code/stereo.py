"""Calibrated two-view diagnostic on real footage. Inputs include hand marked controls."""

import numpy as np, cv2 as cv, json, sys, subprocess
from scipy.optimize import least_squares
from pathlib import Path

cv.setNumThreads(3)


def pose(row, w, h):
    a = np.array(row["fit"], float)
    test = np.array(row["test"], float)

    def intrinsic(f):
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]], float)

    _, r, t = cv.solvePnP(
        a[:, :3].copy(), a[:, 3:].copy(), intrinsic(1000), None, flags=cv.SOLVEPNP_EPNP
    )

    def project(p, data):
        return (
            cv.projectPoints(data[:, :3].copy(), p[:3], p[3:6], intrinsic(p[-1]), None)[
                0
            ][:, 0, :]
            - data[:, 3:]
        )

    p = least_squares(
        lambda p: project(p, a).flatten(),
        np.r_[r.ravel(), t.ravel(), 1000],
        loss="soft_l1",
        f_scale=3,
        bounds=([-np.inf] * 6 + [450], [np.inf] * 6 + [2300]),
    ).x
    K = intrinsic(p[-1])
    R = cv.Rodrigues(p[:3])[0]
    t = p[3:6]
    if np.min((a[:, :3] @ R.T + t)[:, 2]) <= 0:
        raise ValueError("depth")
    fit = np.linalg.norm(project(p, a), axis=1)
    err = np.linalg.norm(project(p, test), axis=1)
    return (
        K,
        R,
        t,
        dict(
            fit_px=fit.tolist(),
            test_px=err.tolist(),
            focal_px=p[-1],
            center=(-R.T @ t).tolist(),
            projection=(K @ np.c_[R, t]).tolist(),
        ),
    )


def stereo(cams, images, out):
    (K1, R1, t1, _), (K2, R2, t2, _) = cams
    r = R2 @ R1.T
    t = t2 - r @ t1
    size = (1280, 720)
    A, B, P1, P2, Q, *_ = cv.stereoRectify(
        K1, None, K2, None, size, r, t, flags=cv.CALIB_ZERO_DISPARITY, alpha=-1
    )
    views = []
    masks = []
    for cam, rot, P, img in zip(cams, [A, B], [P1, P2], images):
        u, v = cv.initUndistortRectifyMap(cam[0], None, rot, P, size, cv.CV_32FC1)
        views.append(cv.remap(img, u, v, cv.INTER_LINEAR))
        masks.append((u >= 4) & (v >= 4) & (u < 1276) & (v < 716))
    gray = [cv.cvtColor(i, cv.COLOR_BGR2GRAY) for i in views]
    if P2[0, 3] >= 0 or abs(P2[1, 3]) > 0.1:
        raise ValueError("Expected horizontal left to right pair")

    def disparity(x, y, d):
        return (
            cv.StereoSGBM_create(
                minDisparity=d,
                numDisparities=512,
                blockSize=5,
                P1=8 * 25,
                P2=32 * 25,
                disp12MaxDiff=1,
                uniquenessRatio=10,
                speckleWindowSize=80,
                speckleRange=2,
                mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
            )
            .compute(x, y)
            .astype("f")
            / 16
        )

    x, y = [cv.copyMakeBorder(im, 0, 0, 520, 520, cv.BORDER_CONSTANT) for im in gray]
    L = disparity(x, y, 0)[:, 520:-520]
    R = disparity(y, x, -512)[:, 520:-520]
    yy, xx = np.indices(L.shape)
    xx2 = np.clip(np.rint(xx - L).astype(int), 0, 1279)
    ok = (
        masks[0]
        & masks[1][yy, xx2]
        & (L > 0)
        & (xx > L)
        & (R[yy, xx2] > -512)
        & (np.abs(L + R[yy, xx2]) <= 1.5)
    )
    pts = cv.reprojectImageTo3D(L, Q)[ok] @ A
    world = (pts - t1) @ R1
    valid = np.isfinite(world).all(1) & (np.linalg.norm(world, axis=1) < 100)
    world = world[valid]
    rgb = views[0][ok][valid][:, ::-1]
    np.savez_compressed(out / "stereo.npz", xyz=world, rgb=rgb)
    cv.imwrite(str(out / "rectified.jpg"), np.vstack(views))
    print("stereo", world.shape)


if __name__ == "__main__":
    controls = json.loads(Path(sys.argv[1]).read_text())
    cams = [pose(row, 1280, 720) for row in controls.values()]
    folder = Path(sys.argv[2])
    out = Path(sys.argv[3])
    out.mkdir(exist_ok=True, parents=True)
    folder.mkdir(exist_ok=True)
    paths = [folder / ("%03d.jpg" % int(i)) for i in controls]
    if len(sys.argv) > 4:
        for i, dest in zip(controls, paths):
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-ss",
                    str(int(i) / 2),
                    "-threads",
                    "4",
                    "-i",
                    sys.argv[4],
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=1280:720",
                    "-q:v",
                    "2",
                    str(dest),
                ],
                check=True,
            )
    imgs = [cv.imread(str(p)) for p in paths]
    if any(i is None or i.shape != (720, 1280, 3) for i in imgs):
        raise ValueError("Frame dimensions")
    stereo(cams, imgs, out)
    info = {k: c[3] for k, c in zip(controls, cams)}
    (out / "poses.json").write_text(json.dumps(info, indent=2))
