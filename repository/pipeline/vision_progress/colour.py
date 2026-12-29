"""Diagnostic colour baseline. Never replaces the main estimates."""

import cv2
import numpy as np
from .pixel import regions
from .io_tools import read, write_json
from .evidence import export


def lab(image):
    return cv2.cvtColor(image.astype("f") / 255, cv2.COLOR_BGR2LAB)


def diagnostic(images, ann, mask_dir, spec, weights, labels, out, **policy):
    if labels[-1] != "unknown":
        raise ValueError("unknown must be last")
    files = read(mask_dir / "frames.csv")
    classes = labels[:-1]
    bank = {}
    for n, boxes in ann["train"].items():
        im = lab(cv2.imread(str(images / n)))
        tags = regions(im.shape[:2], boxes, ann["size"], classes)
        bank[n] = [im[tags == i] for i in range(len(classes))]
    masks = {}
    matrix = np.zeros((len(classes), len(labels)), int)
    for row in files:
        f = row["image"]
        im = lab(cv2.imread(str(images / f)))
        refs = row["reference_images"].split(";")
        dist = np.full(im.shape[:2], np.inf, "f")
        m = np.full(im.shape[:2], len(classes), np.uint8)
        for i in range(len(classes)):
            x = np.concatenate([bank[r][i] for r in refs])
            if not len(x):
                continue
            center = np.median(x, axis=0)
            limit = max(
                5.0, float(np.percentile(np.linalg.norm(x - center, axis=1), 95))
            )
            d = np.linalg.norm(im - center, axis=-1)
            use = (d <= limit) & (d < dist)
            dist[use] = d[use]
            m[use] = i
        masks[f] = m
        if f in ann["test"]:
            y = regions(m.shape, ann["test"][f], ann["size"], classes)
            sel = y >= 0
            np.add.at(matrix, (y[sel], m[sel]), 1)
    result = export(out, spec, masks, labels, weights, **policy)
    write_json(
        out / "evaluation.json",
        dict(
            labels=labels,
            confusion=matrix.tolist(),
            method="CIELAB nearest eligible componentwise median, reference P95 radius, minimum 5",
        ),
    )
    return result
