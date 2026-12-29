"""Verification evaluation. Ground truth is never used in scan preprocessing."""

import numpy as np, json, zipfile
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from scan import MM, table


def truth(z, scene):
    (path,) = [
        n
        for n in z.namelist()
        if "/progress_tracking/" in n
        and n.endswith("/" + scene + "_object_verification_labels.json")
    ]
    src = json.loads(z.read(path))[scene]
    t = {}
    for v in src:
        k = Path(v["reference_file"].replace(chr(92), "/")).stem
        if k in t:
            raise ValueError(k)
        t[k] = int(v["ground_truth_class_object_verification"])
    if not set(t.values()) <= {0, 1}:
        raise ValueError("non-binary")
    return t


def metrics(y, p):
    y = np.asarray(y, bool)
    p = np.asarray(p, bool)
    if not y.size or y.shape != p.shape:
        raise ValueError("missing or misaligned labels")
    tp = int(sum(y & p))
    tn = int(sum(~y & ~p))
    fn = int(sum(y & ~p))
    fp = int(sum(~y & p))
    div = lambda x, y: x / y if y else None
    return dict(
        n=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        positive=int(sum(y)),
        predicted=int(sum(p)),
        bias_pp=100 * (fp - fn) / len(y),
        accuracy=(tp + tn) / len(y),
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        specificity=div(tn, tn + fp),
        f1=div(2 * tp, 2 * tp + fp + fn),
    )


def readscene(z, p):
    data = json.loads(p.read_text())
    truths = truth(z, data["scene"])
    data["missing"] = [a["key"] for a in data["rows"] if a["key"] not in truths]
    data["rows"] = [a for a in data["rows"] if a["key"] in truths]
    x = np.array([a["dist"] for a in data["rows"]])
    if set(truths) != {a["key"] for a in data["rows"]} or len(truths) != len(x):
        raise ValueError(("Mismatch", p))
    return data, x, np.array([truths[a["key"]] for a in data["rows"]])


def tune(archive, folder, out):
    with zipfile.ZipFile(archive) as z:
        dev = [readscene(z, folder / ("scene_%03d.json" % i)) for i in [1, 2, 3]]
    grid = []
    for j, d in enumerate(MM):
        for t in (0.05, 0.10, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            f = [metrics(y, x[:, j] >= t)["f1"] or 0 for _, x, y in dev]
            grid.append(dict(mm=d, coverage=t, mean_f1=np.mean(f), worst_f1=min(f)))
    best = max(
        grid,
        key=lambda a: (
            a["mean_f1"],
            a["worst_f1"],
            -abs(a["mm"] - 50),
            -abs(a["coverage"] - 0.2),
        ),
    )
    table(out / "grid.csv", grid)
    (out / "frozen.json").write_text(json.dumps(best, indent=2))
    print(best)
    return best


def features(a):
    delta = np.sort(np.diff(a["bounds"], axis=0)[0])
    return [*np.log1p(delta), np.log1p(a["area"]), *a["dist"]]


def predict(x, y, train, test):
    if np.intersect1d(train, test).size:
        raise ValueError("overlap")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=2,
    )
    return model.fit(x[train], y[train]).predict(x[test])


def evaluate(out, archives):
    cfg = tune(*archives["ref"], out)
    rows = []
    feat = []
    missing = []
    sources = []
    for tag, (arc, folder) in archives.items():
        with zipfile.ZipFile(arc) as z:
            for path in sorted(folder.glob("scene_*.json")):
                data, x, y = readscene(z, path)
                scene = data["scene"]
                i = int(scene.split("_")[1])
                subset = (
                    ("dev" if i <= 3 else "later")
                    if tag == "ref"
                    else "uc%d" % data["phase"]
                )
                missing.extend(
                    dict(dataset=tag, scene=scene, key=k) for k in data["missing"]
                )
                sources.append(
                    {k: v for k, v in data.items() if k not in ["rows", "missing"]}
                )
                for j, a in enumerate(data["rows"]):
                    span = float(np.max(np.diff(a["bounds"], axis=0)))
                    tuned = int(x[j, MM.index(cfg["mm"])] >= cfg["coverage"])
                    rows.append(
                        dict(
                            dataset=tag,
                            split=subset,
                            scene=scene,
                            phase=data["phase"],
                            guid=a["guid"],
                            category=a["category"],
                            truth=int(y[j]),
                            initial=int(x[j, -1] >= 0.10),
                            frozen=tuned,
                            support100=x[j, -1],
                            support=x[j, MM.index(cfg["mm"])],
                            span_m=span,
                            review=int(span < 0.45),
                            size_gate=int(tuned and span >= 0.45),
                            forward="",
                            leave_out="",
                        )
                    )
                    feat.append(features(a))
    if missing:
        table(out / "unlabeled.csv", missing)
    table(out / "sources.csv", sources)
    x = np.array(feat)
    y = np.array([r["truth"] for r in rows])
    group = np.array(["ref" if r["dataset"] == "ref" else r["split"] for r in rows])
    scene = np.array([int(r["scene"][-3:]) for r in rows])
    for g in np.unique(group):
        train = np.where(group != g)[0]
        test = np.where(group == g)[0]
        for i, k in zip(test, predict(x, y, train, test)):
            rows[i]["leave_out"] = int(k)
    for g, first in [("uc3", 18), ("uc2", 12), ("uc1", 5), ("ref", 4)]:
        train = np.where((group == g) & (scene < first))[0]
        test = np.where((group == g) & (scene >= first))[0]
        for i, k in zip(test, predict(x, y, train, test)):
            rows[i]["forward"] = int(k)
    table(out / "transfer.csv", rows)
    scores = []
    scenes = []
    for split in ["dev", "later", "uc1", "uc2", "uc3"]:
        for subset in ["all", "forward_test"]:
            ids = [
                i
                for i, r in enumerate(rows)
                if r["split"] == split and (subset == "all" or r["forward"] != "")
            ]
            if not ids:
                continue
            for name in ["initial", "frozen", "size_gate", "leave_out"] + (
                ["forward"] if subset == "forward_test" else []
            ):

                def measure(q):
                    return metrics(y[q], [rows[j][name] for j in q])

                biases = []
                for s in sorted(set(scene[ids])):
                    ii = [j for j in ids if scene[j] == s]
                    m = measure(ii)
                    biases.append(abs(m["bias_pp"]))
                    if subset == "all" or name == "forward":
                        scenes.append(dict(split=split, scene=s, method=name, **m))
                scores.append(
                    dict(
                        split=split,
                        subset=subset,
                        method=name,
                        mae_pp=np.mean(biases),
                        **measure(ids),
                    )
                )
    table(out / "transfer_metrics.csv", scores)
    table(out / "transfer_scenes.csv", scenes)


if __name__ == "__main__":
    evaluate(
        Path("results"),
        {"ref": ("ref.zip", Path("fast")), "ioc": ("uc.zip", Path("uc"))},
    )
