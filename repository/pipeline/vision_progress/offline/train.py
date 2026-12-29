"""Fit browser head using training rectangles and DINO features for a new job."""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from ..context import uniform
from ..pixel import encode


def train(images, regions, model, cache, out):
    ann = json.loads(regions.read_text(encoding="utf-8-sig"))
    classes = sorted({box[0] for boxes in ann["train"].values() for box in boxes})
    if len(classes) != 6 or "unknown" in classes:
        raise ValueError("Use six class names excluding unknown")
    if set(ann["train"]) & set(ann.get("test", {})) or any(
        Path(n).name != n for n in ann["train"]
    ):
        raise ValueError("Check reference filenames")
    z = encode([images / n for n in ann["train"]], model, cache)
    pairs = [
        uniform(z[n], cv2.imread(str(images / n)), boxes, classes, ann["size"])
        for n, boxes in ann["train"].items()
        if boxes
    ]
    x, y = [np.concatenate(v) for v in zip(*pairs)]
    if not all((y == i).sum() >= 20 for i in range(len(classes))):
        raise ValueError("Need at least 20 sampled pixels per class")
    clf = LogisticRegression(C=2, class_weight="balanced", max_iter=400).fit(x, y)
    proto = []
    for j in range(len(classes)):
        p = (
            KMeans(n_clusters=20, n_init=2, random_state=42)
            .fit(x[y == j])
            .cluster_centers_
        )
        proto.append((p / np.linalg.norm(p, axis=1, keepdims=True)).round(5).tolist())
    with out.open("x") as f:
        json.dump(
            dict(
                classes=classes,
                proto=np.round(proto, 5).tolist(),
                w=clf.coef_.round(6).tolist(),
                b=clf.intercept_.tolist(),
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    train(*(Path(p) for p in sys.argv[1:]))
