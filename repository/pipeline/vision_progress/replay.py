"""Recompute the dashboard and XML from saved predictions without loading models."""

import argparse, json
from pathlib import Path
from .runner import produce
from .io_tools import read


def replay(run, crops, out, msp=None, field="UID", checks=None, comparison=None):
    load = lambda f: json.loads((run / f).read_text(encoding="utf-8"))
    policy = load("policy.json")
    links = load("links.json")
    pred = load("predictions.json")
    if any(Path(f).name != f for f in pred) or any(
        l["file"] not in pred for l in links
    ):
        raise ValueError("Invalid crop reference")
    out.mkdir(parents=True, exist_ok=False)
    produce(
        out,
        load("quantities.json"),
        links,
        pred,
        policy["classes"],
        policy["rules"],
        crops,
        msp,
        field,
        policy["min_gap"],
        [],
        checks,
        read(comparison) if comparison else [],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "crops", "out", "msp", "checks", "comparison"):
        p.add_argument("--" + key, type=Path, required=key in ("run", "crops", "out"))
    p.add_argument("--field", default="UID")
    replay(**vars(p.parse_args()))
