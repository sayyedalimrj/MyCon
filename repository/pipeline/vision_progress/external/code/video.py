"""ReStage D5.2 pair diagnostic. Supply DINO and the R8 head explicitly."""

from pathlib import Path
import csv, sys, hashlib, json, zipfile
import cv2 as cv, numpy as np, onnxruntime as ort
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from plyfile import PlyData, PlyElement
from scan import samples, table
from vision_progress.visible import visible
from vision_progress.pixel import dense, regions
from vision_progress.context import sample
from vision_progress.evidence import evidence


def hypothesis(category, name):
    if category in ("IfcRailing", "IfcPlate"):
        return "metal"
    if name.startswith(("FB", "WW", "CONC-")) or name in ("W01", "W02"):
        return "concrete"
    if name.startswith("Timber") or name == "RoofStructure":
        return "wood"
    return "unknown"


def export(path, p, rgb):
    a = np.empty(
        len(p),
        dtype=[(c, "f4") for c in "xyz"]
        + [(c, "u1") for c in ["red", "green", "blue"]],
    )
    for c, v in zip(a.dtype.names, [*p.T, *rgb.T]):
        a[c] = v
    PlyData([PlyElement.describe(a, "vertex")]).write(str(path))


def main(weights, head):
    cv.setNumThreads(3)
    out = Path("video_out")
    folder = Path("frames")
    with zipfile.ZipFile("ref.zip") as z:
        geo = samples(z, "dataset/phases/phase_01")
    prods = {
        v["guid"]: v
        for v in csv.DictReader(open("results/products.csv", encoding="utf-8-sig"))
    }
    objs = {}
    for d, x in geo:
        g = d["guid"]
        entry = prods.get(g, {})
        mat = hypothesis(d["category"], entry.get("name", ""))
        objs[g] = dict(
            samples=x,
            area=np.full(len(x), d["area"] / len(x)),
            material=mat,
            activity=entry.get("task") or "unmapped",
        )
    b = np.array([d["bounds"] for d, x in geo])
    a = np.load(out / "stereo.npz")
    p = a["xyz"]
    ok = ((p >= b[:, 0].min(0) - 0.25) & (p <= b[:, 1].max(0) + 0.25)).all(1)
    xyz = p[ok]
    export(out / "pair.ply", xyz, a["rgb"][ok])
    cams = []
    poses = json.loads((out / "poses.json").read_text())
    for i, rec in poses.items():
        n = "%03d.jpg" % int(i)
        cams.append(
            dict(
                size=[1280, 720],
                P=rec["projection"],
                frame=int(i) * 12,
                image=n,
                sha256=hashlib.sha256((folder / n).read_bytes()).hexdigest(),
            )
        )
    spec = visible(xyz, objs, cams)
    ort.disable_telemetry_events()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    net = ort.InferenceSession(weights, opt, providers=["CPUExecutionProvider"])
    h = json.load(open(head)) if head != "-" else None
    ann = json.loads(Path("code/regions.json").read_text())
    labels = ["concrete", "metal", "wood", "other", "unknown"]
    training = {}
    data = {}
    fixed = {}
    local = {}
    for c in cams:
        n = c["image"]
        im = cv.imread(str(folder / n))
        z = dense(net, im)
        data[n] = z
        if h is not None:
            s = softmax(z @ np.array(h["w"]).T + np.array(h["b"]), axis=2)
            y = s.argmax(2).astype("uint8")
            for j, proto in enumerate(h["proto"]):
                ix = y == j
                y[ix] = np.where(
                    (z[ix] @ np.array(proto).T).max(1) >= 0.65, j, len(h["classes"])
                )
            y[s.max(2) < 0.75] = len(h["classes"])
            fixed[n] = cv.resize(y, (1280, 720), interpolation=cv.INTER_NEAREST)
        training[n] = sample(z, im, ann[n], labels[:-1], [1280, 720])
    M = np.zeros((4, 5), int)
    for n, z in data.items():
        (train,) = [k for k in data if k != n]
        x, y = training[train]
        clf = LogisticRegression(C=2, class_weight="balanced", max_iter=400).fit(x, y)
        s = softmax(
            cv.resize((z @ clf.coef_.T + clf.intercept_).astype("f"), (1280, 720)),
            axis=-1,
        )
        mask = s.argmax(2).astype("uint8")
        mask[s.max(2) < 0.55] = 4
        local[n] = mask
        truth = regions(mask.shape, ann[n], [1280, 720], labels[:-1])
        sel = truth >= 0
        np.add.at(M, (truth[sel], mask[sel]), 1)
        im = cv.imread(str(folder / n))
        palette = np.uint8(
            [
                [198, 183, 126],
                [229, 107, 91],
                [52, 160, 253],
                [65, 70, 80],
                [132, 125, 126],
            ]
        )
        cv.imwrite(
            str(out / ("overlay_" + n)),
            cv.addWeighted(im, 0.48, palette[mask], 0.52, 0),
        )
        cv.imwrite(str(out / ("mask_" + n[:-4] + ".png")), mask)
    iou = M.diagonal() / (M.sum(1) + M.sum(0)[:4] - M.diagonal())
    info = dict(
        n_input=len(p),
        n_inside=len(xyz),
        cameras=cams,
        holdout_px=np.mean([r["test_px"] for r in poses.values()]),
        labels=labels,
        rectangles=M.tolist(),
        iou=iou.tolist(),
        miou=float(iou.mean()),
    )
    for name, masks, vocab, rules in [
        (
            "r8",
            fixed,
            (h["classes"] if h else []) + ["unknown"],
            {"metal": ["steel_beam", "steel_frame"]},
        ),
        ("local", local, labels, {a: [a] for a in labels[:3]}),
    ]:
        if not masks:
            continue
        spec["rules"] = rules
        rows, cells = evidence(spec, masks, vocab, distance=0.10, views=2, min_gap=45)
        table(out / (name + ".csv"), rows)
        info[name] = {k: sum(r[k] for r in rows) for k in rows[0] if k.endswith("_m2")}
        info[name]["mapped"] = sum(r["mapped"] for r in rows)
        info[name]["supported"] = sum(r["supported_m2"] > 0 for r in rows)
    info.update(progress_truth=None, writeback=False)
    (out / "diagnostic.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main(*sys.argv[1:])
