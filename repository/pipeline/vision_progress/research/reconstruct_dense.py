"""Common RGB inputs. No ground truth read by either engine. Python 3.12."""

import numpy as np, cv2 as cv, time, sys, json, tempfile, resource, hashlib
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext

cv.setNumThreads(3)


def mvs(gray, K, E, bounds):
    # Explicit plane sweep with clipped zero-mean SAD, 2/3 source agreement.
    h, w = gray[0].shape
    depths = 1 / np.linspace(1 / bounds[1], 1 / bounds[0], 64)
    C = -np.einsum("nji,nj->ni", E[:, :, :3], E[:, :, 3])
    out = []
    for i, base in enumerate(gray):
        idx = sorted(
            (j for j in range(len(E)) if j != i), key=lambda j: (abs(j - i), j)
        )[:3]
        transforms = []
        for j in idx:
            R = E[j, :, :3] @ E[i, :, :3].T
            t = E[j, :, :3] @ (C[i] - C[j])
            transforms.append((j, R, np.outer(t, [0.0, 0.0, 1.0])))
        costs = []
        for z in depths:
            parts = []
            for j, R, T in transforms:
                H = K[j] @ (R + T / z) @ np.linalg.inv(K[i])
                a = cv.warpPerspective(
                    gray[j],
                    H,
                    (w, h),
                    flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                    borderValue=999,
                )
                err = cv.absdiff(a, base)
                parts.append(
                    cv.blur(
                        np.where(a > 260, 120.0, np.minimum(err, 32.0)).astype("f"),
                        (7, 7),
                    )
                )
            u, v, l = parts
            costs.append((u + v + l - np.maximum(np.maximum(u, v), l)) * 0.5)
        c = np.array(costs)
        k = c.argmin(0)
        d = depths[k]
        d[
            (k == 0) | (k == 63) | (c.min(0) > 12) | (cv.blur(abs(base), (7, 7)) < 1.5)
        ] = 0
        out.append(d)
    return np.float32(out)


def sfm(files, images, work):
    import pycolmap as pc

    db = work / "db"
    op = work / "sparse"
    op.mkdir()
    e = pc.FeatureExtractionOptions()
    e.num_threads = 4
    m = pc.FeatureMatchingOptions()
    m.num_threads = 4
    read = pc.ImageReaderOptions()
    read.camera_model = "PINHOLE"
    pc.extract_features(
        db,
        files[0].parent,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=read,
        extraction_options=e,
        device=pc.Device.cpu,
    )
    pc.match_exhaustive(db, matching_options=m, device=pc.Device.cpu)
    opt = pc.IncrementalPipelineOptions()
    opt.random_seed = 42
    opt.num_threads = 4
    opt.min_model_size = 4
    maps = pc.incremental_mapping(db, files[0].parent, op, opt)
    if not maps:
        return None
    model = max(maps.values(), key=lambda x: x.num_reg_images())
    by = {i.name: i for i in model.images.values()}
    ids = np.array([k for k, f in enumerate(files) if f.name in by])
    if len(ids) < 4:
        return None
    E = np.array([by[files[k].name].cam_from_world().matrix() for k in ids])
    K = np.array([by[files[k].name].camera.calibration_matrix() for k in ids])
    pts = np.array([p.xyz for p in model.points3D.values() if p.error < 2])
    z = (pts @ E[0, 2, :3]) + E[0, 2, 3]
    z = z[z > 0]
    if len(z) < 10:
        return None
    bounds = np.quantile(z, [0.01, 0.99]) * [0.7, 1.35]
    im = [cv.cvtColor(images[k], cv.COLOR_BGR2GRAY).astype("f") for k in ids]
    d = mvs([a - cv.blur(a, (13, 13)) for a in im], K, E, bounds)
    return ids, E, K, d


def deep(files, model):
    import torch

    with (
        torch.inference_mode(),
        patch("torch.autocast", lambda *a, **kw: nullcontext()),
    ):
        p = model.inference(
            image=list(map(str, files)), process_res=392, export_dir=None
        )
    d = p.depth.copy()
    if p.conf is not None:
        d[p.conf < np.percentile(p.conf, 10)] = 0
    return np.arange(len(files)), p.extrinsics[:, :3], p.intrinsics, d


def common(z):
    ids, E, K, D = z
    h, w = D.shape[-2:]
    uv = np.indices((h, w))[::-1].reshape(2, -1)
    valid = []
    for i, d in enumerate(D):
        R = E[i, :, :3]
        t = E[i, :, 3:4]
        X = R.T @ (
            (np.linalg.inv(K[i]) @ np.vstack([uv, np.ones(h * w)])) * d.ravel() - t
        )
        ok = np.zeros(h * w, bool)
        for j in range(max(0, i - 2), min(i + 3, len(E))):
            if i == j:
                continue
            p = K[j] @ (E[j, :, :3] @ X + E[j, :, 3:4])
            z = p[2]
            x, y = np.rint(p[:2] / np.maximum(z, 1e-8)).astype(int)
            v = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
            ok[v] |= np.abs(D[j, y[v], x[v]] - z[v]) < 0.04 * z[v]
        valid.append((ok & (d.ravel() > 0)).reshape(h, w))
    return np.array(valid)


def main(engine, roots):
    if engine == "da3":
        import torch

        torch.set_num_threads(4)
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained("da3").to("cpu").eval()
    else:
        pass
    output = Path("out/dense")
    output.mkdir(exist_ok=True, parents=True)
    for root in roots:
        root = Path(root)
        for start in [40, 160]:
            base = output / f"{root.name}_{start}_{engine}"
            if base.with_suffix(".json").exists():
                continue
            paths = sorted((root / "rgb").glob("*.png"))[start : start + 48 : 4]
            assert len(paths) == 12, root
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                (work / "rgb").mkdir()
                files = [work / "rgb" / p.name for p in paths]
                images = [
                    cv.resize(
                        cv.imread(str(p)), (392, 294), interpolation=cv.INTER_AREA
                    )
                    for p in paths
                ]
                for f, im in zip(files, images):
                    cv.imwrite(str(f), im)
                hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
                t = time.perf_counter()
                res = (
                    deep(files, model) if engine == "da3" else sfm(files, images, work)
                )
                if res is not None:
                    mask = common(res)
                elapsed = time.perf_counter() - t
                row = dict(
                    scene=root.name,
                    start=start,
                    engine=engine,
                    elapsed=elapsed,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    registered=len(res[0]) if res else 0,
                    frames=[f.name for f in paths],
                    hashes=hashes,
                )
                if res is not None:
                    ids, E, K, D = res
                    np.savez_compressed(
                        str(base) + ".npz", ids=ids, E=E, K=K, D=D, mask=mask
                    )
                base.with_suffix(".json").write_text(json.dumps(row))
                print(base, row["registered"], elapsed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
