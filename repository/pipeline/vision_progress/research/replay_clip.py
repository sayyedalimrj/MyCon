"""Re-encode from a real calibrated clip. Cached design, annotation protocol, visibility and alignment required."""

from pathlib import Path
import tempfile, json, csv, hashlib, sys, time
import numpy as np, cv2 as cv
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from change import read_video


def segment(clip, kit, root):
    from vision_progress.context import predict_all
    from vision_progress.evidence import export
    from progress import xml

    ann = json.load(open(kit / "regions.json"))
    names = list(ann["frame"])
    frames, _ = read_video(clip)
    if len(frames) != len(names):
        raise ValueError("use matching annotations for this clip")

    def small(x):
        return (
            cv.resize(x, (45, 80), interpolation=cv.INTER_AREA).astype(float).flatten()
        )

    cost = cdist(
        [small(f) for f in frames],
        [small(cv.imread(str(kit / "case/rectified" / k))) for k in names],
        "cityblock",
    ) / (45 * 80 * 3)
    r, j = linear_sum_assignment(cost)
    if cost[r, j].max() > 10:
        raise ValueError("calibration mismatch")
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work:
        for i, k in zip(r, j):
            # Preserve the decoded pixels even for .jpg keys
            (Path(work) / names[k]).write_bytes(
                cv.imencode(".png", frames[i])[1].tobytes()
            )
        predict_all(
            Path(work),
            ann,
            Path("data/dino.onnx"),
            Path(work) / "cache",
            root,
            variant="descriptor",
        )
    report = json.load(open(root / "evaluation.json"))
    masks = {k: cv.imread(str(root / (k + ".png")), 0) for k in names}
    weights = {
        v["activity_id"]: float(v["activity_weight"])
        for v in csv.DictReader(open(kit / "case/schedule.csv", encoding="utf-8-sig"))
    }
    s = export(
        root, json.load(open(kit / "robust.json")), masks, report["labels"], weights
    )
    m = np.array(report["confusion"])
    tp = m.diagonal()
    iou = tp / (m.sum(1) + m.sum(0)[:-1] - tp)
    ev = {d["activity"]: d["pct"] for d in s["rows"] if d["supported_m2"] > 0}
    xml(
        "r5/review/study/data/baseline.xml",
        root / "Clip_evidence.xml",
        ev,
        "Re-encoded clip visual support %",
    )
    audit = dict(
        sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),
        order=[names[k] for k in j],
        mean_abs_pixel=cost[r, j].mean(),
        miou=iou.mean(),
        iou=iou.tolist(),
        support_pct=s["weighted"],
    )
    (root / "replay.json").write_text(json.dumps(audit, indent=2))
    print(audit["miou"], s["weighted"])


def geometry(clip, engine, root):
    from reconstruct_dense import sfm, deep, common, resource

    if engine == "da3":
        import torch

        torch.set_num_threads(4)
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained("da3").to("cpu").eval()
    else:
        pass
    frames, _ = read_video(clip)
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    for start in range(0, len(frames) - 11, 12):
        frames12 = frames[start : start + 12]
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            (w / "rgb").mkdir()
            files = [w / f"rgb/{i:04d}.png" for i in range(12)]
            h, b = frames12[0].shape[:2]
            size = tuple(max(14, round(28 * x / max(h, b)) * 14) for x in [b, h])
            ims = [cv.resize(im, size, interpolation=cv.INTER_AREA) for im in frames12]
            for f, im in zip(files, ims):
                cv.imwrite(str(f), im)
            hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
            tick = time.perf_counter()
            res = sfm(files, ims, w) if engine == "sfm" else deep(files, model)
            if res is not None:
                mask = common(res)
            row = dict(
                engine=engine,
                start=start,
                seconds=time.perf_counter() - tick,
                hashes=hashes,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                registered=0,
            )
            if res is not None:
                ids, E, K, D = res
                row.update(
                    registered=len(ids),
                    supported_rays=int(mask.sum()),
                    fraction=float(mask.mean()),
                )
                np.savez_compressed(
                    root / f"{start}_{engine}.npz", ids=ids, E=E, K=K, D=D, mask=mask
                )
            rows.append(row)
    (root / (engine + ".json")).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    root = Path("out/clip")
    src = Path("vlm/example/demo.mp4")
    if sys.argv[1] == "semantic":
        segment(src, Path("kit"), root)
    elif sys.argv[1] in ("sfm", "da3"):
        geometry(src, sys.argv[1], root)
    else:
        raise ValueError("semantic / sfm / da3")
