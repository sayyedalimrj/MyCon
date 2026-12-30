"""Region and pixel metrics have distinct units. No automatic WBS approval."""

import csv, json, hashlib
from pathlib import Path
import cv2 as cv, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
from vision_progress.pixel import regions
from vision_progress.context import uniform
from vision_progress.evidence import export

cv.setNumThreads(1)
O = Path("out/semantic")
O.mkdir(exist_ok=True, parents=True)


def write(path, a):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, a[0])
        w.writeheader()
        w.writerows(a)


def metrics(task, name, labels, y, p):
    rows = []
    for k, v in enumerate(labels):
        a = y == k
        b = p == k
        tp = (a & b).sum()
        rows.append(
            dict(
                task=task,
                method=name,
                label=v,
                n=a.sum(),
                tp=tp,
                fp=(b & ~a).sum(),
                fn=(a & ~b).sum(),
                precision=tp / max(1, b.sum()),
                recall=tp / max(1, a.sum()),
                F1=2 * tp / max(1, a.sum() + b.sum()),
                IoU=tp / max(1, (a | b).sum()),
            )
        )
    print(task, name, "mIoU", np.mean([r["IoU"] for r in rows]), flush=True)
    return rows


def pixel(kit):
    ann = json.load(open(kit / "regions.json"))
    classes = json.load(open(kit / "desc90/evaluation.json"))["labels"][:-1]
    frames = kit / "case/rectified"
    train = {}
    zs = {}
    test = {}
    truth = []
    names = ann["frame"]
    for f in names:
        im = cv.imread(str(frames / f))
        key = hashlib.sha256((frames / f).read_bytes()).hexdigest()
        z = np.load(next((kit / "dino_cache").glob("*-" + key + "-v1.npy")))
        zs[f] = z
        if f in ann["train"]:
            train[f] = uniform(z, im, ann["train"][f], classes, ann["size"])
        else:
            mask = regions(im.shape, ann["test"][f], ann["size"], classes)
            test[f] = mask >= 0
            truth.append(mask[test[f]])
    weights = {
        r["activity_id"]: float(r["activity_weight"])
        for r in csv.DictReader(open(kit / "case/schedule.csv", encoding="utf-8-sig"))
    }
    spec = json.load(open(kit / "robust.json"))
    rows = []
    for mode in ["R5_DINO", "balanced_prototypes"]:
        masks = {}
        memo = {}
        dest = O / mode
        dest.mkdir(exist_ok=True)
        for f, z in zs.items():
            if mode == "R5_DINO":
                m = cv.imread(str(kit / "desc90" / (f + ".png")), 0)
            else:
                keys = tuple(
                    k for k in train if abs(names[f] - names[k]) > 90 and f != k
                )
                if keys not in memo:
                    X, Y = map(np.concatenate, zip(*(train[k] for k in keys)))
                    net = LogisticRegression(
                        C=2, class_weight="balanced", max_iter=400
                    ).fit(X, Y)
                    centres = np.stack([X[Y == i].mean(0) for i in net.classes_])
                    memo[keys] = (
                        net,
                        centres / np.linalg.norm(centres, axis=1, keepdims=True),
                    )
                net, centres = memo[keys]
                scores = z @ net.coef_.T + net.intercept_ + 5 * z @ centres.T
                prob = softmax(cv.resize(scores, (im.shape[1], im.shape[0])), axis=-1)
                m = net.classes_[prob.argmax(-1)].astype("uint8")
                m[prob.max(-1) < 0.55] = len(classes)
            masks[f] = m
            if mode != "R5_DINO":
                cv.imwrite(str(dest / (f + ".png")), m)
        y = np.concatenate(truth)
        p = np.concatenate([masks[f][test[f]] for f in test])
        rows += metrics("R8_27_pixels", mode, classes, y, p)
        for v in [1, 2]:
            sub = dest / str(v)
            sub.mkdir(exist_ok=True)
            r = export(sub, spec, masks, classes + ["unknown"], weights, views=v)
            print(mode, v, r["weighted"], flush=True)
    return rows


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def patches():
    sess = ort.SessionOptions()
    sess.intra_op_num_threads = 2
    md = lambda f: ort.InferenceSession(
        "data/" + f + ".onnx", sess, providers=["CPUExecutionProvider"]
    )
    clip = md("clip/vision_model_quantized")
    txt = md("clip/text_model_quantized")
    dn = md("dino")
    tok = Tokenizer.from_file("data/clip/tokenizer.json")
    words = ["wood", "concrete", "metal", "other"]
    tokens = [
        tok.encode("a photo of " + s).ids
        for s in [
            "a wooden building component",
            "exposed concrete",
            "a steel construction member",
            "the outdoor background and sky",
        ]
    ]
    text = unit(
        np.concatenate(
            [
                txt.run(None, {"input_ids": np.array([t], dtype="int64")})[0]
                for t in tokens
            ]
        )
    )
    a = json.load(open("r3/code/regions.json"))
    xs = []
    ys = []
    scene = []
    fil = []
    for name, boxes in a.items():
        im = cv.imread("r3/frames/" + name)
        for c, x, y, u, v in boxes:
            crop = (
                cv.resize(im[y:v, x:u], (224, 224), interpolation=cv.INTER_CUBIC)[
                    :, :, ::-1
                ]
                / 255.0
            )
            xs.append(crop)
            ys.append(words.index(c))
            scene.append(name)
            fil.append(dict(frame=name, x=x, y=y, w=u - x, h=v - y, reference=c))
    y = np.array(ys)
    imgs = np.stack(xs)
    scene = np.array(scene)
    rows = []
    methods = {}
    for tag, net, mean, std in [
        ("DINO", dn, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        (
            "CLIP",
            clip,
            [0.48145466, 0.4578275, 0.40821073],
            [0.26862954, 0.26130258, 0.27577711],
        ),
    ]:
        data = ((imgs - mean) / std).transpose(0, 3, 1, 2).astype("f")
        x = np.concatenate(
            [net.run(None, {"pixel_values": b})[0] for b in np.array_split(data, 10)]
        )
        x = unit(x[:, 0] if x.ndim == 3 else x)
        if tag == "CLIP":
            methods["CLIP_zero"] = (x @ text.T).argmax(-1)
        for count in [1, 3]:
            p = np.zeros_like(y)
            for scene_name in a:
                use = scene != scene_name
                cent = unit(
                    np.stack([x[use & (y == k)][:count].mean(0) for k in range(4)])
                )
                p[~use] = (x[~use] @ cent.T).argmax(-1)
            methods[tag + "_" + str(count)] = p
    for name, p in methods.items():
        rows += metrics("Aachen_30_crops", name, words, y, p)
        for record, n in zip(fil, p):
            record[name] = words[n]
    write(O / "crops.csv", fil)
    return rows


if __name__ == "__main__":
    a = pixel(Path("kit"))
    write(O / "pixels.csv", a)
    b = patches()
    write(O / "regions.csv", b)
