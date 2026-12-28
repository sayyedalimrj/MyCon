"""Blocked, same-video reference comparison. Never feed these labels into MSP."""

import argparse
from pathlib import Path
import json
import numpy as np
from .models import Clip, digest
from .io_tools import save, write_json


def folds(frames, hashes, sources, gap, count=5):
    frames = np.array(frames)
    if gap < 1 or count < 2 or len(set(frames)) < count:
        raise ValueError(
            "Need distinct frames for temporal folds and positive frame gap"
        )
    for group in np.array_split(np.unique(frames), count):
        test = np.flatnonzero(np.isin(frames, group))
        blocked = {sources[i] for i in test}
        duplicates = {hashes[i] for i in test}
        train = [
            i
            for i, f in enumerate(frames)
            if (f < group[0] - gap or f > group[-1] + gap)
            and hashes[i] not in duplicates
            and sources[i] not in blocked
        ]
        if not train:
            raise ValueError("No training examples outside temporal holdout")
        yield train, test


def compare(x, rows, gap):
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    fields = [[r[k] for r in rows] for k in ("frame", "sha256", "source_hash")]
    for n, (train, test) in enumerate(folds(*fields, gap), 1):
        for i in test:
            # One nearest reference per query. No project identifiers or planned materials.
            sim = x[train] @ x[i]
            j = train[int(sim.argmax())]
            rows[i].update(
                fold=n,
                nearest=rows[j]["reference"],
                example=rows[j]["file"],
                similarity=round(float(sim.max()), 4),
            )
    return rows


def benchmark(run, crops, reviews, aliases, weights, out, gap):
    read = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
    pred = read(run / "predictions.json")
    links = read(run / "links.json")
    classes = read(run / "policy.json")["classes"]
    refs, labels = read(reviews), read(aliases)
    frames = {}
    for l in links:
        if frames.setdefault(l["file"], l["frame"]) != l["frame"]:
            raise ValueError("Ambiguous frame")
    rows = []
    data = []
    for f, r in sorted(pred.items()):
        if Path(f).name != f:
            raise ValueError("Invalid filename")
        b = (crops / f).read_bytes()
        ref = refs[f]
        if not digest(b) == ref["sha256"] == r["sha256"] or not ref["source_hash"]:
            raise ValueError("Reference image mismatch")
        label = labels[ref["label"]]
        if label not in classes:
            raise ValueError("Unknown mapping")
        data.append(b)
        rows.append(
            dict(
                file=f,
                frame=frames[f],
                sha256=r["sha256"],
                source_hash=ref["source_hash"],
                reference=label,
                primary=r["label"],
                descriptive=r["descriptive"]["label"],
                clip=r["clip"]["label"],
            )
        )
    model = Clip(weights, classes)
    features = np.concatenate(
        [model.encode(data[i : i + 4]) for i in range(0, len(data), 4)]
    )
    compare(features, rows, gap)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "comparison.csv", rows)
    summary = {}
    for k in ("primary", "descriptive", "clip", "nearest"):
        by_label = {}
        for label in sorted({r["reference"] for r in rows}):
            group = [r for r in rows if r["reference"] == label]
            by_label[label] = [sum(r[k] == label for r in group), len(group)]
        summary[k] = dict(
            match=sum(r[k] == r["reference"] for r in rows),
            total=len(rows),
            by_label=by_label,
        )
    write_json(out / "reference_scores.json", dict(gap=gap, folds=5, methods=summary))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "crops", "reviews", "aliases", "weights", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--gap", type=int, required=True)
    benchmark(**vars(p.parse_args()))
