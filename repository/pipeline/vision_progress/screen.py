"""Open-vocabulary screening of projected crops. Never awards physical progress."""

import hashlib

import cv2
import numpy as np

from .io_tools import save
from .models import Clip


def screen(spec, images, weights, classes, out):
    crops = []
    rows = []
    for link in spec["links"]:
        f = images / link["image"]
        if (
            f.parent != images
            or hashlib.sha256(f.read_bytes()).hexdigest() != link["sha256"]
        ):
            raise ValueError("crop source")
        g = link["guid"]
        el = spec["elements"][g]
        if len(link["idx"]) < 12:
            continue
        im = cv2.imread(str(f))
        m = np.zeros(im.shape[:2], "uint8")
        x, y = np.array(link["uv"]).T
        if np.ptp(x) * np.ptp(y) < 4000:
            continue
        m[y, x] = 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        im[m == 0] //= 5
        a, b, w, h = cv2.boundingRect(m)
        crops.append(cv2.imencode(".jpg", im[b : b + h, a : a + w])[1].tobytes())
        rows.append(
            dict(
                activity=el["activity"],
                guid=g,
                frame=link["frame"],
                material=el["material"],
            )
        )
    if not rows:
        raise ValueError("No eligible crop")
    model = Clip(weights, classes)
    for i in range(0, len(rows), 8):
        for r, v in zip(rows[i : i + 8], model.predict(crops[i : i + 8]), strict=True):
            r.update(candidate=v["label"], margin=v["margin"], status="review_only")
    save(out, rows)
