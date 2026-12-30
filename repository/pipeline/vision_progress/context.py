"""Cross-fitted multiscale descriptors for a small annotated reference set."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression

from .io_tools import save, write_json
from .pixel import encode, regions


def context(z):
    parts = [z]
    for sigma in (1.2, 3.0):
        avg = np.concatenate(
            [cv2.GaussianBlur(x, (0, 0), sigma) for x in np.array_split(z, 6, axis=-1)],
            axis=-1,
        )
        parts += [avg * 0.5, (z - avg) * 0.7]
    return np.concatenate(parts, axis=2)


def sample(z, bgr, boxes, classes, size):
    h, w = bgr.shape[:2]
    truth = regions((h, w), boxes, size, classes)
    gen = np.random.default_rng(42)
    coords = []
    for box in boxes:
        hits = np.argwhere(
            (regions((h, w), [box], size, classes) >= 0)
            & (truth == classes.index(box[0]))
        )
        if len(hits):
            coords.append(
                hits[gen.choice(len(hits), min(180, len(hits)), replace=False)]
            )
    yy, xx = np.unique(np.vstack(coords), axis=0).T
    uv = np.c_[
        (xx + 0.5) * z.shape[1] / w - 0.5, (yy + 0.5) * z.shape[0] / h - 0.5
    ].astype("f")[:, None, :]
    x = np.concatenate(
        [
            cv2.remap(p, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[
                :, 0, :
            ]
            for p in np.array_split(z, 12, axis=-1)
        ],
        1,
    )
    return x, truth[yy, xx]


def uniform(z, bgr, boxes, classes, size):
    h, w = bgr.shape[:2]
    y = regions((h, w), boxes, size, classes)
    yy, xx = np.where(y >= 0)
    ix = np.random.default_rng(42).choice(len(xx), min(850, len(xx)), False)
    xx, yy = xx[ix], yy[ix]
    uv = np.c_[
        (xx + 0.5) * z.shape[1] / w - 0.5, (yy + 0.5) * z.shape[0] / h - 0.5
    ].astype("f")[:, None, :]
    x = np.concatenate(
        [
            cv2.remap(p, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[
                :, 0, :
            ]
            for p in np.array_split(z, 12, axis=-1)
        ],
        1,
    )
    return x, y[yy, xx]


def predict_all(
    images,
    ann,
    model,
    cache,
    out,
    gap=90,
    threshold=0.55,
    encoder=encode,
    variant="context",
):
    if variant not in ("context", "descriptor"):
        raise ValueError("variant")
    transform, sampler = (
        (context, sample) if variant == "context" else (lambda z: z, uniform)
    )
    if gap < 0 or not 0 <= threshold <= 1:
        raise ValueError("Invalid policy")
    out.mkdir(exist_ok=True, parents=True)
    names = ann["frame"]
    if (
        set(names) != set(ann["train"]) | set(ann["test"])
        or set(ann["train"]) & set(ann["test"])
        or any(Path(n).name != n for n in names)
    ):
        raise ValueError("Expected disjoint sets of local filenames")
    classes = sorted({b[0] for boxes in ann["train"].values() for b in boxes})
    if not 2 <= len(classes) < 254 or "unknown" in classes:
        raise ValueError("Invalid vocabulary")
    h = {f: hashlib.sha256((images / f).read_bytes()).hexdigest() for f in names}
    z = encoder([images / f for f in sorted(names)], model, cache)
    train = {
        f: sampler(
            transform(z[f]), cv2.imread(str(images / f)), boxes, classes, ann["size"]
        )
        for f, boxes in ann["train"].items()
        if boxes
    }
    clf_by_set = {}
    records = []
    matrix = np.zeros((len(classes), len(classes) + 1), dtype=np.int64)
    for f in sorted(names, key=names.get):
        key = tuple(
            sorted(t for t in train if h[f] != h[t] and abs(names[t] - names[f]) > gap)
        )
        if not key:
            raise ValueError("No eligible reference frames")
        if key not in clf_by_set:
            x, y = [np.concatenate(v) for v in zip(*(train[t] for t in key))]
            if len(np.unique(y)) < 2:
                raise ValueError("Not enough reference classes")
            clf_by_set[key] = LogisticRegression(
                C=2, class_weight="balanced", max_iter=400
            ).fit(x, y)
        clf = clf_by_set[key]
        height, width = cv2.imread(str(images / f)).shape[:2]
        logits = transform(z[f]) @ clf.coef_.T + clf.intercept_
        logits = cv2.resize(logits, (width, height)).reshape(height, width, -1)
        if len(clf.classes_) == 2:
            logits = np.concatenate([0 * logits, logits], axis=-1)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        m = clf.classes_[p.argmax(-1)].astype("uint8")
        m[p.max(-1) < threshold] = len(classes)
        if not cv2.imwrite(str(out / (f + ".png")), m):
            raise OSError(f)
        records.append(
            dict(
                image=f,
                frame=names[f],
                sha256=h[f],
                reference_images=";".join(key),
                is_test=f in ann["test"],
            )
        )
        if f in ann["test"]:
            y = regions(m.shape, ann["test"][f], ann["size"], classes)
            sel = y >= 0
            np.add.at(matrix, (y[sel], m[sel]), 1)
    save(out / "frames.csv", records)
    write_json(
        out / "evaluation.json",
        dict(
            labels=classes + ["unknown"],
            confusion=matrix.tolist(),
            threshold=threshold,
            gap=gap,
        ),
    )
