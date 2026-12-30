"""One ETH3D high-res scene, a partial protocol, not the leaderboard."""

from reconstruct_dense import (
    cv,
    sfm,
    deep,
    common,
    np,
    Path,
    tempfile,
    hashlib,
    time,
    resource,
    json,
    sys,
)


def run(method):
    root = Path("data/eth/pipes")
    files = sorted((root / "images/dslr_images_undistorted").glob("*.JPG"))
    out = Path("out/eth")
    out.mkdir(exist_ok=True, parents=True)
    if method == "da3":
        import torch

        torch.set_num_threads(4)
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained("da3").to("cpu").eval()
    else:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        b = Path(tmp)
        (b / "rgb").mkdir()
        imgs = [
            cv.resize(cv.imread(str(x)), (392, 266), interpolation=cv.INTER_AREA)
            for x in files
        ]
        paths = [b / "rgb" / (x.stem + ".png") for x in files]
        for p, im in zip(paths, imgs):
            cv.imwrite(str(p), im)
        now = time.perf_counter()
        res = sfm(paths, imgs, b) if method == "sfm" else deep(paths, model)
        if res is not None:
            mask = common(res)
        elapsed = time.perf_counter() - now
        meta = dict(
            registered=0 if res is None else len(res[0]),
            elapsed=elapsed,
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            files=[p.name for p in files],
            hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        )
        if res is not None:
            ids, E, K, D = res
            np.savez_compressed(
                out / (method + ".npz"), ids=ids, E=E, K=K, D=D, mask=mask
            )
        (out / (method + ".json")).write_text(json.dumps(meta))


def evaluate():
    from evaluate_dense import align, backproject, grid, surface
    import pycolmap as pc, xml.etree.ElementTree as ET
    from plyfile import PlyData

    out = Path("out/eth")
    root = Path("data/eth/pipes")
    ref = pc.Reconstruction(root / "dslr_calibration_undistorted")
    by = {i.name.split("/")[-1]: i for i in ref.images.values()}
    ply = root / "dslr_scan_eval"
    v = PlyData.read(ply / "scan1.ply")["vertex"]
    T = np.fromstring(
        ET.parse(ply / "scan_alignment.mlp").find(".//MLMatrix44").text, sep=" "
    ).reshape(4, 4)
    x = np.stack([v[k] for k in "xyz"], 1).astype("f") @ T[:3, :3].T.astype("f") + T[
        :3, 3
    ].astype("f")
    a = json.loads((out / "sfm.json").read_text())
    b = json.loads((out / "da3.json").read_text())
    assert a["hashes"] == b["hashes"]
    poses = [by[n] for n in a["files"]]
    centers = np.array([i.projection_center() for i in poses])
    # Angular z-buffer of laser returns in score views. Full laser scan is not the denominator.
    target = []
    for i in poses[7:]:
        E = i.cam_from_world().matrix().astype("f")
        K = np.diag([392 / 6220, 266 / 4141, 1]) @ i.camera.calibration_matrix()
        d = np.full(266 * 392, np.inf)
        for part in np.array_split(x, 20):
            p = (K @ E[:, :3]) @ part.T + (K @ E[:, 3:4])
            z = p[2]
            u, v = np.floor(p[:2] / np.where(z > 1e-6, z, 1)).astype("int64")
            good = (z > 0) & (u >= 0) & (v >= 0) & (u < 392) & (v < 266)
            np.minimum.at(d, v[good] * 392 + u[good], z[good])
        d = d.reshape(266, 392)
        target.append(backproject(K, E, d, np.isfinite(d)))
    y = grid(np.vstack(target))
    rows = {}
    for k in ["da3", "sfm"]:
        if not (out / (k + ".npz")).exists():
            rows[k] = {"status": "no model"}
            continue
        z = np.load(out / (k + ".npz"))
        try:
            s, R, t, C, ok = align(z, centers, 7)
        except ValueError as ex:
            rows[k] = dict(status=str(ex))
            continue
        p = np.vstack(
            [
                backproject(K, E, d, m)
                for K, E, d, m, g in zip(z["K"], z["E"], z["D"], z["mask"], ok)
                if not g
            ]
        )
        x = grid(s * p @ R.T + t)
        rows[k] = surface(x, y)
        np.savez_compressed(
            out / (k + "_surface.npz"), points=x.astype("f"), reference=y.astype("f")
        )
    (out / "scores.json").write_text(json.dumps(rows, indent=2))
    print(rows)


if __name__ == "__main__":
    evaluate() if sys.argv[1] == "evaluate" else run(sys.argv[1])
