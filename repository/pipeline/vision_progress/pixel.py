"""Dense patch transfer from labelled regions, followed by multiview surface integration."""

from pathlib import Path
import json, hashlib, argparse
import cv2
import numpy as np
from .io_tools import save, write_json


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def dense(model, image):
    # Overlapping square inputs preserve aspect ratio and the native learned token grid.
    h, w = image.shape[:2]
    side = min(h, w)
    rows = round(h * 32 / side)
    cols = round(w * 32 / side)
    im = cv2.resize(image, (cols * 7, rows * 7), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((rows, cols, 384), np.float32)
    for y in np.unique(np.linspace(0, rows - 32, int(np.ceil(rows / 24)), dtype=int)):
        for x in np.unique(
            np.linspace(0, cols - 32, int(np.ceil(cols / 24)), dtype=int)
        ):
            patch = im[7 * y : 7 * y + 224, 7 * x : 7 * x + 224, ::-1]
            v = (
                (patch / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            ).astype("f")
            raw = model.run(None, {"pixel_values": v.transpose(2, 0, 1)[None]})[0]
            z = unit(raw[0, 1:].reshape(16, 16, 384))
            canvas[y : y + 32, x : x + 32] += np.concatenate(
                [cv2.resize(t, (32, 32)) for t in np.split(z, 6, axis=-1)], axis=-1
            )
    return unit(canvas)


def encode(frames, model_path, cache):
    import onnxruntime as rt

    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 4
    m = rt.InferenceSession(str(model_path), opt, providers=["CPUExecutionProvider"])
    cache.mkdir(exist_ok=True, parents=True)
    tag = hashlib.sha256(model_path.read_bytes()).hexdigest()
    result = {}
    for path in frames:
        key = hashlib.sha256(path.read_bytes()).hexdigest()
        dest = cache / (tag + "-" + key + "-v1.npy")
        if not dest.exists():
            np.save(dest, dense(m, cv2.imread(str(path))))
        result[path.name] = np.load(dest)
    return result


def regions(shape, boxes, size, labels):
    h, w = shape[:2]
    result = np.full((h, w), -1, np.int16)
    for k, x, y, a, b in boxes:
        if not (0 <= x < a <= size[0] and 0 <= y < b <= size[1]):
            raise ValueError("Invalid annotation")
        i, j, u, v = np.rint(
            np.array([x, y, a, b]) * [w, h, w, h] / np.tile(size, 2)
        ).astype(int)
        result[j:v, i:u] = labels.index(k)
    return result


def features(bgr, h, w):
    # Interpolate DINO tokens, add local colour to preserve material boundaries.

    pix = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(pix.astype("f") / 255, cv2.COLOR_BGR2LAB) / np.array(
        [175, 45, 45], "f"
    )
    return lab


def predict(images, annotations, model, cache, out, gap=90, threshold=0.55):
    from sklearn.linear_model import LogisticRegression

    a = annotations
    labels = sorted({b[0] for boxes in a["train"].values() for b in boxes})
    if not 2 <= len(labels) < 254 or not 0 <= threshold <= 1 or gap < 0:
        raise ValueError("Invalid policy")
    names = set(a["frame"])
    if names != set(a["train"]) | set(a["test"]) or set(a["train"]) & set(a["test"]):
        raise ValueError("Invalid split")
    if any(Path(f).name != f for f in names):
        raise ValueError("Invalid image name")
    hashes = {f: hashlib.sha256((images / f).read_bytes()).hexdigest() for f in names}
    z = encode([images / f for f in sorted(names)], model, cache)
    train = {}
    for f, boxes in a["train"].items():
        im = cv2.imread(str(images / f))
        h, w = im.shape[:2]
        h, w = min(h, 288), min(w, 288)
        y = regions((h, w), boxes, a["size"], labels)
        yy, xx = np.where(y >= 0)
        if not len(xx):
            continue
        ix = np.random.default_rng(42).choice(len(xx), min(850, len(xx)), replace=False)
        yy, xx = yy[ix], xx[ix]
        # Sample the same bilinear feature field used at inference.
        uv = np.stack(
            [
                (xx + 0.5) * z[f].shape[1] / w - 0.5,
                (yy + 0.5) * z[f].shape[0] / h - 0.5,
            ],
            1,
        ).astype("f")[:, None, :]
        desc = np.concatenate(
            [
                cv2.remap(
                    t, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )[:, 0, :]
                for t in np.split(z[f], 6, axis=-1)
            ],
            1,
        )
        train[f] = (np.c_[desc, features(im, h, w)[yy, xx]], y[yy, xx])
    matrix = np.zeros((len(labels), len(labels) + 1), int)
    masks = {}
    stats = []
    models = {}
    for f, boxes in a["test"].items():
        idx = tuple(
            sorted(
                t
                for t in train
                if hashes[t] != hashes[f] and abs(a["frame"][f] - a["frame"][t]) > gap
            )
        )
        if not idx:
            raise ValueError("Empty training split")
        if idx not in models:
            x, y = [np.concatenate(v) for v in zip(*(train[t] for t in idx))]
            models[idx] = LogisticRegression(
                C=2, class_weight="balanced", max_iter=400
            ).fit(x, y)
        clf = models[idx]
        im = cv2.imread(str(images / f))
        h, w = im.shape[:2]
        token = z[f] @ clf.coef_[:, :-3].T
        logits = (
            cv2.resize(token, (w, h)).reshape(h, w, -1)
            + features(im, h, w) @ clf.coef_[:, -3:].T
            + clf.intercept_
        )
        if len(clf.classes_) == 2:
            logits = np.concatenate([np.zeros_like(logits), logits], axis=-1)
        prob = np.exp(logits - logits.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        mask = clf.classes_[prob.argmax(-1)].astype("uint8")
        mask[prob.max(-1) < threshold] = len(labels)
        masks[f] = mask
        truth = regions(im.shape, boxes, a["size"], labels)
        valid = truth >= 0
        np.add.at(matrix, (truth[valid], mask[valid]), 1)
        stats.append(
            dict(
                image=f,
                sha256=hashes[f],
                references=len(idx),
                reference_images=";".join(idx),
                annotated=int(valid.sum()),
                correct=int((truth == mask).sum()),
                abstained=int((mask[valid] == len(labels)).sum()),
            )
        )
        if not cv2.imwrite(str(out / (f + ".png")), mask):
            raise IOError(f)
    save(out / "frames.csv", stats)
    write_json(
        out / "evaluation.json",
        dict(
            labels=labels + ["unknown"],
            confusion=matrix.tolist(),
            threshold=threshold,
            gap=gap,
            model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        ),
    )
    return masks, labels + ["unknown"]


def integrate(spec, masks, labels, distance=0.10, views=2, min_gap=45, baseline=None):
    if not np.isfinite(distance) or distance <= 0 or views < 1 or min_gap < 1:
        raise ValueError("Invalid gate")
    per = {}
    groups = {}
    crop = {}
    for g, e in spec["elements"].items():
        area = np.array(e["area"], float)
        dist = np.array(e["distance_m"], float)
        if (
            area.shape != dist.shape
            or not len(area)
            or not np.isfinite([area, dist]).all()
            or min(area) <= 0
            or min(dist) < 0
        ):
            raise ValueError("Surface area or distance")
        seen = np.zeros(len(area), int)
        good = seen.copy()
        bad = seen.copy()
        used = []
        hashes = set()
        expected = spec["rules"].get(e["material"], [])
        for l in sorted(
            (l for l in spec["links"] if l["guid"] == g), key=lambda l: l["frame"]
        ):
            if l["sha256"] in hashes or any(
                abs(l["frame"] - i) < min_gap for i in used
            ):
                continue
            hashes.add(l["sha256"])
            used.append(l["frame"])
            im = masks[l["image"]]
            ix = np.asarray(l["idx"], int)
            uv = np.asarray(l["uv"], int)
            if (
                uv.shape != (len(ix), 2)
                or (uv < 0).any()
                or (uv >= [im.shape[1], im.shape[0]]).any()
                or (ix < 0).any()
                or (ix >= len(area)).any()
                or len(set(ix)) != len(ix)
            ):
                raise ValueError("Bad observation")
            values = im[uv[:, 1], uv[:, 0]]
            crop.setdefault(l["file"], []).extend(values.tolist())
            match = np.isin(values, [labels.index(k) for k in expected if k in labels])
            unknown = values == labels.index("unknown")
            if baseline is not None:
                key = baseline[l["file"]]
                match[:] = key in expected
                unknown[:] = key == "unknown"
            seen[ix] += 1
            good[ix[match]] += 1
            bad[ix[~match & ~unknown]] += 1
        gated = dist <= distance
        accepted = (good >= views) & (bad == 0) & gated
        row = dict(
            guid=g,
            activity=e["activity"],
            material=e["material"],
            design_m2=float(area.sum()),
            visible_m2=float(area[(seen >= views) & gated].sum()),
            supported_m2=float(area[accepted].sum()),
            conflict_m2=float(area[(good > 0) & (bad > 0) & gated].sum()),
        )
        per[g] = row
        groups.setdefault(e["activity"], []).append(row)
    summary = {}
    for k, rows in groups.items():
        v = {
            x: sum(r[x] for r in rows)
            for x in ("design_m2", "visible_m2", "supported_m2", "conflict_m2")
        }
        summary[k] = dict(
            activity=k,
            **v,
            pct=100 * v["supported_m2"] / v["design_m2"]
            if v["supported_m2"] > 0
            else None,
        )
    return (
        summary,
        per,
        {k: labels[int(np.bincount(v).argmax())] for k, v in crop.items()},
    )


def main():
    p = argparse.ArgumentParser()
    for k in ("images", "regions", "model", "cache", "out", "surface"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--gap", type=int, default=90)
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--min-gap", type=int, default=45)
    a = p.parse_args()
    spec = json.loads(a.surface.read_text())
    ann = json.loads(a.regions.read_text())
    for l in spec["links"]:
        f = l["image"]
        if (
            f not in ann["test"]
            or Path(f).name != f
            or ann["frame"][f] != l["frame"]
            or l["guid"] not in spec["elements"]
            or hashlib.sha256((a.images / f).read_bytes()).hexdigest() != l["sha256"]
        ):
            raise ValueError("Image or link mismatch")
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(
        a.out / "settings.json",
        dict(
            min_gap=a.min_gap,
            gap=a.gap,
            threshold=a.threshold,
            surface_sha256=hashlib.sha256(a.surface.read_bytes()).hexdigest(),
        ),
    )
    masks, labels = predict(a.images, ann, a.model, a.cache, a.out, a.gap, a.threshold)
    scores = []
    for distance in (0.05, 0.10, 0.15):
        for views in (1, 2, 3):
            s, e, c = integrate(spec, masks, labels, distance, views, a.min_gap)
            scores.extend(dict(distance=distance, views=views, **v) for v in s.values())
            if distance == 0.10 and views == 2:
                save(a.out / "elements.csv", list(e.values()))
                write_json(a.out / "crop_labels.json", c)
    save(a.out / "sensitivity.csv", scores)


if __name__ == "__main__":
    main()
