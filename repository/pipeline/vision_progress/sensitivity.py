"""Blocked image retrieval ablations. These diagnostics do not write schedules."""

import json, argparse
from pathlib import Path
import numpy as np
from .models import Clip, digest
from .benchmark import folds
from .io_tools import read, save, write_json


def ablate(features, rows, ids, gap):
    x = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    fields = [[r[k] for r in rows] for k in ("frame", "sha256", "source_hash")]
    for train, test in folds(*fields, gap):
        for i in test:
            r = rows[i]
            for key, subset in [
                ("time", train),
                ("disjoint", [j for j in train if ids[i].isdisjoint(ids[j])]),
            ]:
                r[key + "_available"] = any(
                    rows[j]["reference"] == r["reference"] for j in subset
                )
                r[key + "_count"] = len(subset)
                if subset:
                    j = subset[int(np.argmax(x[subset] @ x[i]))]
                    r[key] = rows[j]["reference"]
                    r[key + "_example"] = rows[j]["file"]
                else:
                    r[key] = ""
                    r[key + "_example"] = ""
    return rows


def metrics(rows, k):
    classes = sorted({r["reference"] for r in rows})
    f1 = []
    for c in classes:
        tp = sum(r[k] == r["reference"] == c for r in rows)
        f1.append(
            2
            * tp
            / (sum(r[k] == c for r in rows) + sum(r["reference"] == c for r in rows))
        )
    return dict(
        correct=sum(r[k] == r["reference"] for r in rows),
        n=len(rows),
        macro_f1=float(np.mean(f1)),
        available=sum(r[k + "_available"] for r in rows)
        if k in ("time", "disjoint")
        else None,
    )


def run(report, comparison, crops, weights, out, gap):
    rows = read(comparison)
    links = json.loads((report / "links.json").read_text())
    policy = json.loads((report / "policy.json").read_text())
    files = {r["file"]: r for r in rows}
    if len(files) != len(rows) or set(files) != {l["file"] for l in links}:
        raise ValueError("Missing or duplicated evidence")
    ids = []
    images = []
    for r in rows:
        f = r["file"]
        if Path(f).name != f:
            raise ValueError("Invalid file")
        b = (crops / f).read_bytes()
        if digest(b) != r["sha256"]:
            raise ValueError("Crop mismatch")
        r["frame"] = int(r["frame"])
        idx = {l["guid"] for l in links if l["file"] == f and l["frame"] == r["frame"]}
        if not idx:
            raise ValueError("Unlinked crop")
        ids.append(idx)
        images.append(b)
    model = Clip(weights, policy["classes"])
    x = np.concatenate(
        [model.encode(images[i : i + 4]) for i in range(0, len(images), 4)]
    )
    ablate(x, rows, ids, gap)
    scores = {
        k: metrics(rows, k)
        for k in ("primary", "descriptive", "clip", "time", "disjoint")
    }
    out.mkdir(exist_ok=False, parents=True)
    save(out / "ablation.csv", rows)
    write_json(out / "scores.json", dict(gap=gap, methods=scores))
    print(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("report", "comparison", "crops", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--gap", type=int, required=True)
    run(**vars(p.parse_args()))
