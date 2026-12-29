"""One-command evaluation for calibrated video and a registered metric scan."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .capture_lock import verify
from .colour import diagnostic
from .context import predict_all
from .evidence import export
from .io_tools import write_json
from .visible import visible


def survey(
    video,
    manifest,
    raw,
    regions,
    rules,
    weights,
    model,
    cache,
    out,
    variant="descriptor",
    depth_filter="median",
    gap=90,
    threshold=0.55,
    distance=0.10,
    views=2,
    min_gap=45,
    capture_lock=None,
):
    if capture_lock is None:
        raise ValueError(
            "Missing capture lock. Review inputs and use capture_lock first."
        )
    inputs = dict(
        video=video,
        manifest=manifest,
        raw=raw,
        regions=regions,
        rules=rules,
        weights=weights,
        model=model,
    )
    source = verify(capture_lock, inputs)

    cfg, ann, policy, w = [
        json.loads(path.read_text(encoding="utf-8-sig"))
        for path in (manifest, regions, rules, weights)
    ]
    source["design_sha256"] = hashlib.sha256(
        json.dumps(
            sorted(cfg["elements"], key=lambda el: el["guid"]),
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    names = {i: n for n, i in ann["frame"].items()}
    if len(names) != len(ann["frame"]) or any(
        Path(n).name != n or not n.endswith(".png") for n in names.values()
    ):
        raise ValueError("Use unique frame numbers and PNG basenames")
    objs = {e["guid"]: e for e in cfg["elements"]}
    if not objs or len(objs) != len(cfg["elements"]):
        raise ValueError("missing or duplicate elements")
    if any(type(n) is not int or n < 0 for n in names):
        raise ValueError("Use nonnegative integer frame numbers")
    if len(cfg["cameras"]) < views:
        raise ValueError("Insufficient cameras")
    if set(w) != {o["activity"] for o in objs.values()}:
        raise ValueError("Schedule and geometry differ")
    out.mkdir(parents=True, exist_ok=False)
    images = out / "images"
    images.mkdir()
    cap = cv2.VideoCapture(str(video))
    i = 0
    dims = {}
    try:
        while cap.grab():
            if i in names:
                ok, bgr = cap.retrieve()
                if not ok or not cv2.imwrite(str(images / names[i]), bgr):
                    raise OSError("Decode")
                dims[i] = list(bgr.shape[1::-1])
            i += 1
    finally:
        cap.release()
    if set(names) != set(dims):
        raise ValueError("Video missing frames")
    cams = []
    for c in cfg["cameras"]:
        i = c["frame"]
        if i not in names:
            continue
        if dims[i] != c["size"]:
            raise ValueError("Camera dimensions")
        cams.append(
            dict(
                c,
                image=names[i],
                sha256=hashlib.sha256((images / names[i]).read_bytes()).hexdigest(),
            )
        )
    if len(cams) < views or len(set(c["frame"] for c in cams)) != len(cams):
        raise ValueError("Camera selection")
    spec = visible(
        np.load(raw, allow_pickle=False), objs, cams, depth_filter=depth_filter
    )
    if not spec["links"]:
        raise ValueError("No observations")
    spec["rules"] = policy
    write_json(out / "surface.json", spec)
    predict_all(
        images, ann, model, cache, out / "masks", gap, threshold, variant=variant
    )
    labels = json.loads((out / "masks/evaluation.json").read_text())["labels"]
    masks = {
        n: cv2.imread(str(out / "masks" / (n + ".png")), 0) for n in names.values()
    }
    diagnostic(
        images,
        ann,
        out / "masks",
        spec,
        w,
        labels,
        out / "colour",
        distance=distance,
        views=views,
        min_gap=min_gap,
    )
    if verify(capture_lock, inputs) != {
        k: v for k, v in source.items() if k != "design_sha256"
    }:
        raise ValueError("Inputs changed during analysis")
    write_json(out / "capture.json", source)
    write_json(
        out / "policy.json",
        dict(
            variant=variant,
            depth_filter=depth_filter,
            gap=gap,
            threshold=threshold,
            distance=distance,
            views=views,
            min_gap=min_gap,
            cameras=len(cams),
            input_frames=len(names),
        ),
    )
    return export(
        out, spec, masks, labels, w, distance=distance, views=views, min_gap=min_gap
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "video",
        "manifest",
        "raw",
        "regions",
        "rules",
        "weights",
        "model",
        "cache",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--capture-lock", required=True, type=Path)
    p.add_argument("--variant", choices=["descriptor", "context"], default="descriptor")
    for k, v in [
        ("gap", 90),
        ("threshold", 0.55),
        ("distance", 0.10),
        ("views", 2),
        ("min-gap", 45),
    ]:
        p.add_argument("--" + k, type=type(v), default=v)
    p.add_argument("--depth-filter", choices=["min", "median"], default="median")
    result = survey(**vars(p.parse_args()))
    print(
        "Provisional weighted evidence",
        result["weighted"],
        "semantic ceiling",
        result["semantic_ceiling"],
    )
