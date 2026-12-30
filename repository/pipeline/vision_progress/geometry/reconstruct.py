"""Fixed RGB windows. No reference trajectory is read here."""

from pathlib import Path
import argparse, tempfile, time, json, shutil


def windows(root, starts):
    for start in starts:
        files = sorted((root / "rgb").glob("*.png"))[start : start + 80 : 5]
        if len(files) != 16:
            raise ValueError("16 frames required")
        yield start, files


def sfm(files):
    import pycolmap as pc

    with tempfile.TemporaryDirectory() as tmp:
        b = Path(tmp)
        d = b / "frames"
        d.mkdir()
        db = b / "database.db"
        models = b / "models"
        models.mkdir()
        for f in files:
            shutil.copyfile(f, d / f.name)
        e = pc.FeatureExtractionOptions()
        e.num_threads = 4
        m = pc.FeatureMatchingOptions()
        m.num_threads = 4
        pc.extract_features(
            db,
            d,
            camera_mode=pc.CameraMode.SINGLE,
            extraction_options=e,
            device=pc.Device.cpu,
        )
        pc.match_exhaustive(db, matching_options=m, device=pc.Device.cpu)
        opts = pc.IncrementalPipelineOptions()
        opts.random_seed = 42
        opts.num_threads = 4
        opts.min_model_size = 4
        maps = pc.incremental_mapping(db, d, models, opts)
        if not maps:
            return {}, dict(models=0)
        model = max(maps.values(), key=lambda x: x.num_reg_images())
        return {
            i.name: i.projection_center().tolist() for i in model.images.values()
        }, dict(
            models=len(maps),
            points=model.num_points3D(),
            reprojection_px=model.compute_mean_reprojection_error(),
        )


def da3(model, files, res=280):
    import torch
    from unittest.mock import patch
    from contextlib import nullcontext

    # upstream unconditionally enables fp16 autocast on CPU. Keep full precision locally.
    with (
        torch.inference_mode(),
        patch("torch.autocast", lambda *a, **kw: nullcontext()),
    ):
        pred = model.inference(
            image=list(map(str, files)), process_res=res, export_dir=None
        )
    e = pred.extrinsics
    return {
        f.name: (-a[:3, :3].T @ a[:3, 3]).tolist()
        for f, a in zip(files, e, strict=True)
    }, dict(res=res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["sfm", "da3"])
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--weights", default="da3")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.method == "da3":
        import torch

        torch.set_num_threads(5)
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained(a.weights).to("cpu").eval()
    for root in a.roots:
        for start, files in (
            windows(root, [0, 240, 480])
            if (root / "rgb").exists()
            else [(0, sorted(root.glob("*.jpg")))]
        ):
            before = time.monotonic()
            poses, meta = sfm(files) if a.method == "sfm" else da3(model, files)
            rec = dict(
                method=a.method,
                sequence=root.name,
                start=start,
                frames=[f.name for f in files],
                centres=poses,
                elapsed=time.monotonic() - before,
                **meta,
            )
            print(root.name, start, len(poses), meta, flush=True)
            (a.out / f"{root.name}_{start}_{a.method}.json").write_text(
                json.dumps(rec, allow_nan=False)
            )
