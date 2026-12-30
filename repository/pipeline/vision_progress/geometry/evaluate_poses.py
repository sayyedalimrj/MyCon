"""Independent external trajectory test. No test frame enters the transform."""

from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.spatial.distance import pdist
from control import fit, apply


def evaluate(folder, root):
    rows = []
    coverage = []
    for path in sorted(folder.glob("*_sfm.json")):
        c = json.loads(path.read_text())
        if c["sequence"] == "rectified":
            continue
        d = json.loads(path.with_name(path.name.replace("_sfm", "_da3")).read_text())
        assert c["frames"] == d["frames"] and len(c["frames"]) == 16
        gt = np.loadtxt(root / c["sequence"] / "groundtruth.txt")
        names = c["frames"]
        times = np.array([float(Path(n).stem) for n in names])
        delta = np.min(abs(times[:, None] - gt[:, 0]), axis=1)
        if delta.max() > 0.02 or times.min() < gt[0, 0] or times.max() > gt[-1, 0]:
            raise ValueError("timestamp outside reference")
        y = np.array([np.interp(times, gt[:, 0], v) for v in gt[:, 1:4].T]).T
        complete = all(set(names) == set(r["centres"]) for r in [c, d])
        for r in [c, d]:
            coverage.append(
                dict(
                    scene=r["sequence"],
                    start=r["start"],
                    method=r["method"],
                    registered=len(r["centres"]),
                    selected=16,
                    complete_pair=complete,
                    elapsed_s=r["elapsed"],
                    rss_mib=r.get("rss_mib"),
                )
            )
            if not complete:
                continue
            x = np.array([r["centres"][n] for n in names])
            m = fit(x[:8], y[:8])
            err = np.linalg.norm(apply(x[8:], m) - y[8:], axis=1)
            ma = np.abs(pdist(x[8:]) * m[0] - pdist(y[8:]))
            rows.append(
                dict(
                    scene=c["sequence"],
                    start=c["start"],
                    method=r["method"],
                    train=8,
                    held_out=8,
                    scale=m[0],
                    rmse_mm=1000 * np.sqrt(np.mean(err**2)),
                    pair_mae_mm=1000 * ma.mean(),
                    max_gap_ms=1000 * delta.max(),
                )
            )
    with open(folder / "coverage.csv", "w") as f:
        w = csv.DictWriter(f, coverage[0])
        w.writeheader()
        w.writerows(coverage)
    if not rows:
        raise ValueError("no complete pairs")
    with open(folder / "benchmark.csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for method in ["sfm", "da3"]:
        a = [r for r in rows if r["method"] == method]
        print(
            method,
            "pooled RMSE",
            np.mean([r["rmse_mm"] ** 2 for r in a]) ** 0.5,
            "MAE pairs",
            np.mean([r["pair_mae_mm"] for r in a]),
        )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
