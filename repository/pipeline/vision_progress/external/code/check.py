"""Recompute aggregate scores from individual predictions, independently of the model code."""

from audit import read
from pathlib import Path
import xml.etree.ElementTree as ET
import math


def main(folder):
    v = read(folder / "transfer.csv")
    assert len(v) == len(set((x["dataset"], x["scene"], x["guid"]) for x in v)) == 5002
    assert len(read(folder / "unlabeled.csv")) == 80
    cfg = __import__("json").loads((folder / "frozen.json").read_text())
    assert (cfg["mm"], cfg["coverage"]) == (75, 0.5)
    for m in read(folder / "transfer_metrics.csv"):
        a = [
            i
            for i in v
            if i["split"] == m["split"] and (m["subset"] == "all" or i["forward"] != "")
        ]
        name = m["method"]
        assert len(a) == int(m["n"])
        for key, y, p in [
            ("tp", "1", "1"),
            ("tn", "0", "0"),
            ("fn", "1", "0"),
            ("fp", "0", "1"),
        ]:
            assert sum((i["truth"], i[name]) == (y, p) for i in a) == int(m[key])
        errors = []
        for s in {i["scene"] for i in a}:
            b = [int(i[name]) - int(i["truth"]) for i in a if i["scene"] == s]
            errors.append(abs(100 * sum(b) / len(b)))
        assert math.isclose(sum(errors) / len(errors), float(m["mae_pp"]), abs_tol=1e-9)
        tp, fp, fn = [int(m[k]) for k in ("tp", "fp", "fn")]
        if m["f1"]:
            assert math.isclose(float(m["f1"]), 2 * tp / (2 * tp + fp + fn))
    xml = ET.parse(folder / "Review.xml")
    assert len(xml.findall(".//{*}Task")) == 12
    assert not any(
        xml.findall(".//{*}" + k)
        for k in [
            "PercentComplete",
            "PhysicalPercentComplete",
            "ActualFinish",
            "ActualWork",
        ]
    )
    assert all(r["writeback"] == "blocked" for r in read(folder / "change.csv"))
    print(
        "PASS | 5002 paired records, all confusion matrices, scene MAE, F1, status exclusions"
    )


if __name__ == "__main__":
    main(Path("results"))
