"""Independent controls and paired activity evidence. Never approves the schedule."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def geometry(rows, tolerance_m):
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Predeclare a positive RMSE tolerance in metres")
    if (
        len(rows) < 4
        or len({r["id"] for r in rows}) != len(rows)
        or any(not r["id"].strip() or r["role"] != "holdout" for r in rows)
    ):
        raise ValueError("Use at least four distinct independent holdout controls")
    a, b = [
        np.array([[float(r[p + "_" + k]) for k in "xyz"] for r in rows])
        for p in ("ref", "observed")
    ]
    for points in (a, b):
        if (
            not np.isfinite(points).all()
            or np.linalg.matrix_rank(points - points[0]) < 3
        ):
            raise ValueError("Need finite controls spanning 3D")
    dist = np.linalg.norm(a - b, axis=1)
    rmse = float(np.sqrt(np.mean(dist**2)))
    return dict(
        count=len(rows),
        rmse_m=rmse,
        threshold_m=tolerance_m,
        within_rmse=rmse <= tolerance_m,
        p95_m=float(np.percentile(dist, 95)),
        max_m=float(dist.max()),
        bias_xyz_m=(b - a).mean(axis=0).tolist(),
        residuals_m={r["id"]: float(d) for r, d in zip(rows, dist)},
    )


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def change(first, second):
    a, b = [read(d, "capture") for d in (first, second)]
    if (
        not a["site"]
        or a["site"] != b["site"]
        or a["captured"] >= b["captured"]
        or a["sha256"]["video"] == b["sha256"]["video"]
    ):
        raise ValueError(
            "Two different videos from the same site, ordered by survey day, required"
        )
    if not a.get("design_sha256") or a["design_sha256"] != b.get("design_sha256"):
        raise ValueError("Different sampled BIM")
    for key in ("rules", "model", "weights"):
        if a["sha256"][key] != b["sha256"][key]:
            raise ValueError("Changed " + key)

    def basis(d):
        spec = read(d, "surface")
        with (d / "elements.csv").open(encoding="utf-8-sig") as f:
            entries = {
                row["guid"]: (row["activity"], row["material"], float(row["design_m2"]))
                for row in csv.DictReader(f)
            }
        return (
            entries,
            {g: el["area"] for g, el in spec["elements"].items()},
            {
                k: v
                for k, v in read(d, "policy").items()
                if k not in ("cameras", "input_frames")
            },
        )

    if basis(first) != basis(second):
        raise ValueError("Measurement basis or policy differs")
    r, s = [
        {t["activity"]: t for t in read(d, "result")["rows"]} for d in (first, second)
    ]
    if set(r) != set(s):
        raise ValueError("Unmatched WBS")
    rows = []
    colour = []
    for d in (first, second):
        colour.append(
            {t["activity"]: t["pct"] for t in read(d / "colour", "result")["rows"]}
            if (d / "colour/result.json").exists()
            else {}
        )
    for k, x in r.items():
        y = s[k]
        if x["design_m2"] != y["design_m2"] or x["weight"] != y["weight"]:
            raise ValueError("Different baseline")
        diff = None if None in (x["pct"], y["pct"]) else y["pct"] - x["pct"]
        left, right = [t.get(k) for t in colour]
        control = None if None in (left, right) else right - left
        reason = (
            "insufficient_evidence"
            if None in (control, diff)
            else (
                "direction_conflict"
                if np.sign(diff) != np.sign(control)
                else "check_independent_quantities"
            )
        )
        rows.append(
            dict(
                activity=k,
                before_pct=x["pct"],
                after_pct=y["pct"],
                delta_evidence_pp=diff,
                delta_visible_m2=y["visible_m2"] - x["visible_m2"],
                colour_delta_pp=control,
                reason=reason,
                review=True,
                auto_approved=False,
            )
        )
    return dict(
        site=a["site"],
        start=a["captured"],
        end=b["captured"],
        rows=rows,
        warning="Changes in evidence can reflect visibility or changed reference annotations. Check the baseline and independent quantities before approval.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="cmd", required=True)
    g = cmd.add_parser("controls")
    g.add_argument("csv", type=Path)
    g.add_argument("tolerance_m", type=float)
    c = cmd.add_parser("compare")
    c.add_argument("first", type=Path)
    c.add_argument("second", type=Path)
    args = p.parse_args()
    if args.cmd == "controls":
        with args.csv.open(encoding="utf-8-sig") as f:
            result = geometry(list(csv.DictReader(f)), args.tolerance_m)
    else:
        result = change(args.first, args.second)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
