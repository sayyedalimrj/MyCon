"""Generate Android AR task map & reconcile unapproved observations with visual support."""

import argparse, csv, json, math
from pathlib import Path


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def bind(rows, tasks):
    by = {t["activity_id"]: t for t in tasks}
    if len(by) != len(tasks):
        raise ValueError("duplicate task")
    out = []
    seen = set()
    for r in rows:
        ids = [r[k].strip() for k in ("project", "crs", "floor", "anchor")]
        plan = float(r["plan"])
        if (
            tuple(ids) in seen
            or not 0 <= plan <= 100
            or not all(ids[i] for i in [0, 1, 3])
        ):
            raise ValueError("ambiguous QR or invalid plan")
        task = by[r["activity_id"]]
        seen.add(tuple(ids))
        out.append(
            dict(
                zip(("project", "crs", "floor", "anchor"), ids),
                wbs=task["wbs_code"],
                title=task["activity_name"],
                plan=plan,
            )
        )
    return out


def reconcile(plan, events, tasks, ledger):
    def key(r):
        return tuple(r[k] for k in ("project", "crs", "floor", "anchor", "wbs"))

    mapping = {key(t): t for t in plan}
    by = {t["wbs_code"]: t["activity_id"] for t in tasks}
    if len(by) != len(tasks):
        raise ValueError("duplicate WBS")
    visual = {v["id"]: v["evidence_pct"] for v in ledger["activities"]}
    for e in events:
        t = mapping[key(e)]
        n = float(e["observed_pct"])
        p = t["plan"]
        if (
            not 0 <= n <= 100
            or e["status"] != "manual_review_only"
            or p != e["planned_pct"]
            or t["title"] != e["title"]
            or not math.isclose(n - p, e["variance_pp"], abs_tol=1e-6)
        ):
            raise ValueError("incompatible record")
        aid = by[t["wbs"]]
        yield dict(
            **t,
            activity=aid,
            time_ms=e["saved_utc_ms"],
            reported=n,
            variance_pp=n - p,
            visual_support=visual.get(aid),
            action="review_only",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("binding", type=Path)
    p.add_argument("schedule", type=Path)
    p.add_argument("--review", type=Path, nargs=2, metavar=("EVENTS", "LEDGER"))
    a = p.parse_args()
    tasks = read(a.schedule)
    result = bind(read(a.binding), tasks)
    if a.review:
        events, ledger = a.review
        result = list(
            reconcile(
                result,
                [json.loads(v) for v in events.read_text().splitlines() if v.strip()],
                tasks,
                json.loads(ledger.read_text()),
            )
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
