"""Side-by-side paired diagnostics on the same registered surface cells."""

from .pixel import integrate
from .io_tools import read, save, write_json
from .sensitivity import metrics
import argparse, json
from pathlib import Path
import cv2, numpy as np


def compare(out, spec, comparison, min_gap=45):
    e = json.loads((out / "evaluation.json").read_text())
    labels = e["labels"]
    M = np.array(e["confusion"])
    masks = {f.name[:-4]: cv2.imread(str(f), 0) for f in out.glob("*.png")}
    denominator = M.sum(1) + M.sum(0)[:-1] - np.diag(M)
    iou = np.divide(
        np.diag(M), denominator, out=np.zeros(len(denominator)), where=denominator > 0
    )
    if not M.sum():
        raise ValueError("Empty evaluation regions")
    rows = read(comparison)
    summary, _, c = integrate(spec, masks, labels, min_gap=min_gap)
    if set(c) != {r["file"] for r in rows} or len(c) != len(rows):
        raise ValueError("Comparison mismatch")
    for r in rows:
        r["pixel"] = c[r["file"]]
        for k in ("time_available", "disjoint_available"):
            r[k] = r[k] == "True"
    save(out / "crop_comparison.csv", rows)
    result = {}
    for k in ("primary", "descriptive", "clip", "time", "disjoint", "pixel"):
        result[k] = metrics(rows, k)
        if k != "pixel":
            other, _, _ = integrate(
                spec,
                masks,
                labels,
                min_gap=min_gap,
                baseline={r["file"]: r[k] for r in rows},
            )
            for t in summary:
                summary[t][k] = other[t]["pct"]
    # Cluster by original image. Same-video dependence remains between clusters.
    frames = sorted({r["source_hash"] for r in rows})
    groups = np.array(
        [
            [
                sum(
                    (
                        int(r["pixel"] == r["reference"])
                        - int(r["time"] == r["reference"])
                    )
                    for r in rows
                    if r["source_hash"] == f
                ),
                sum(r["source_hash"] == f for r in rows),
            ]
            for f in frames
        ]
    )
    boot = groups[
        np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    ].sum(1)
    interval = np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975])
    save(out / "area_comparison.csv", list(summary.values()))
    write_json(
        out / "summary.json",
        dict(
            crops=result,
            iou=iou.tolist(),
            miou=iou[denominator > 0].mean(),
            accuracy=M.trace() / M.sum(),
            annotated=int(M.sum()),
            paired_bootstrap=interval.tolist(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "surface", "comparison"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--min-gap", type=int, default=45)
    a = p.parse_args()
    compare(a.out, json.loads(a.surface.read_text()), a.comparison, a.min_gap)
