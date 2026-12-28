"""Generate calibrated dense-mask links for arbitrary rectified site videos."""

import argparse, json, hashlib
from pathlib import Path
import cv2, numpy as np
from scipy.spatial import cKDTree
from .io_tools import project, write_json


def prepare(video, manifest, raw, regions, rules, out):
    config = json.loads(manifest.read_text())
    refs = json.loads(regions.read_text())
    cloud = np.load(raw, allow_pickle=False)
    if (
        cloud.ndim != 2
        or cloud.shape[1] != 3
        or not len(cloud)
        or not np.isfinite(cloud).all()
    ):
        raise ValueError("Expected registered, unprojected XYZ in metres")
    tree = cKDTree(cloud)
    names = {i: f for f, i in refs["frame"].items()}
    if len(names) != len(refs["frame"]) or any(
        Path(n).name != n or not n.endswith(".png") for n in names.values()
    ):
        raise ValueError("Use unique frame numbers and PNG basenames")
    if any(
        c["frame"] not in names or names[c["frame"]] not in refs["test"]
        for c in config["cameras"]
    ):
        raise ValueError("Each camera needs a test frame")
    out.mkdir(parents=True, exist_ok=False)
    images = out / "images"
    images.mkdir()
    cap = cv2.VideoCapture(str(video))
    i = 0
    hashes = {}
    while cap.grab():
        if i in names:
            ok, frame = cap.retrieve()
            dest = images / names[i]
            if not ok or not cv2.imwrite(str(dest), frame):
                raise ValueError("Frame decode")
            hashes[i] = hashlib.sha256(dest.read_bytes()).hexdigest()
        i += 1
    cap.release()
    if set(hashes) != set(names):
        raise ValueError("Missing frames")
    crops = out / "crops"
    crops.mkdir()
    meta, links = project(video, manifest, crops, include_uv=True)
    if not links:
        raise ValueError("No visible elements")
    for e in config["elements"]:
        meta[e["guid"]]["distance_m"] = tree.query(np.asarray(e["samples"]))[0].tolist()
    for l in links:
        l.update(image=names[l["frame"]], sha256=hashes[l["frame"]])
    write_json(
        out / "surface.json",
        dict(elements=meta, links=links, rules=json.loads(rules.read_text())),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("video", "manifest", "raw", "regions", "rules", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    prepare(**vars(p.parse_args()))
