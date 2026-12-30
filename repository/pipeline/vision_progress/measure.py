"""Estimate visually evidenced extent. Never turn unobserved work into an observed zero."""

import math
import numpy as np
from collections import defaultdict, Counter
import xml.etree.ElementTree as ET


def measure(meta, links, pred, rules, classes, min_gap=1):
    seen = defaultdict(list)
    for r in links:
        if r["guid"] not in meta:
            raise ValueError("unmapped element")
        seen[r["guid"]].append(r)
    elements = []
    activities = defaultdict(list)
    for guid, el in meta.items():
        expected = rules.get(el["material"], [])
        area = np.array(el["area"], float)
        if not len(area) or not np.isfinite(area).all() or min(area) <= 0:
            raise ValueError("bad area")
        visible = np.zeros(len(area), int)
        conflict = visible.copy()
        hits = visible.copy()
        agree = visible.copy()
        stable = visible.copy()
        disputed = visible.copy()
        by_frame = set()
        by_image = set()
        votes = Counter()
        files = []
        for r in sorted(seen[guid], key=lambda x: x["frame"]):
            if any(abs(r["frame"] - n) < min_gap for n in by_frame):
                continue
            res = pred[r["file"]]
            identity = res.get("sha256") or r["file"]
            if identity in by_image:
                continue
            by_image.add(identity)
            by_frame.add(r["frame"])
            label = res["label"]
            votes[label] += 1
            files.append(r["file"])
            idx = np.unique(np.array(r["idx"], int))
            if not len(idx) or idx.min() < 0 or idx.max() >= len(area):
                raise ValueError("invalid index")
            visible[idx] += 1
            checks = [
                label,
                res.get("clip", {}).get("label"),
                res.get("descriptive", {}).get("label"),
            ]
            if label in expected and len(set(checks)) == 1:
                stable[idx] += 1
            if any(k not in (None, "unknown") and k not in expected for k in checks):
                disputed[idx] += 1
            if label in expected:
                hits[idx] += 1
                if res.get("clip", {}).get("label") == label:
                    agree[idx] += 1
            elif label != "unknown":
                conflict[idx] += 1
        support = (hits >= 2) & (conflict == 0)

        joint = (stable >= 2) & (disputed == 0)

        def pct(mask):
            return round(float(100 * area[mask].sum() / area.sum()), 2)

        status = "unseen" if not files else "unresolved"
        if files and not expected:
            status = "requires_inspection"
        elif np.any(support):
            status = "extensive" if pct(support) >= 95 else "partial"
        elif np.any((hits > 0) & (conflict > 0)):
            status = "mixed"
        elif np.any(conflict >= 2):
            status = "different_surface"
        a = dict(
            guid=guid,
            activity=el["activity"],
            design=el["material"],
            weight=float(el["weight"]),
            status=status,
            views=len(files),
            joint_pct=pct(joint) if joint.any() else None,
            two_view_pct=pct(visible >= 2),
            estimate_pct=pct(support) if support.any() else None,
            corroborated_pct=pct(support & (agree > 0)) if support.any() else None,
            observed=" | ".join(
                f"{classes[k][0]} ({n})" for k, n in votes.most_common()
            ),
            files=files,
        )
        if not math.isfinite(a["weight"]) or a["weight"] <= 0:
            raise ValueError("bad quantity weight")
        elements.append(a)
        activities[a["activity"]].append(a)
    result = {}
    for key, rows in activities.items():
        total = sum(x["weight"] for x in rows)
        supported = [x for x in rows if x["estimate_pct"] is not None]
        result[key] = dict(
            activity=key,
            parts=len(rows),
            joint_pct=round(
                sum(x["weight"] * (x["joint_pct"] or 0) for x in rows) / total, 2
            )
            if any(x["joint_pct"] is not None for x in rows)
            else None,
            with_evidence=len(supported),
            estimate_pct=round(
                sum(x["weight"] * x["estimate_pct"] for x in supported) / total, 2
            )
            if supported
            else None,
            paired_pct=round(
                sum(x["weight"] * x["two_view_pct"] for x in rows) / total, 2
            ),
        )
    return elements, result


def msp(source, dest, results, field="188743731", quality=None):
    if source.resolve() == dest.resolve():
        raise ValueError("Separate forecast file required")
    ns = "http://schemas.microsoft.com/project"
    ET.register_namespace("", ns)
    tree = ET.parse(source)
    done = set()
    for task in tree.findall(".//{*}Task"):
        key = (
            task.findtext("{*}UID")
            if field == "UID"
            else next(
                (
                    a.findtext("{*}Value")
                    for a in task.findall("{*}ExtendedAttribute")
                    if a.findtext("{*}FieldID") == field
                ),
                None,
            )
        )
        if key not in results:
            continue
        if key in done:
            raise ValueError("ambiguous schedule link")
        done.add(key)
        row = results[key]
        row.update(
            name=task.findtext("{*}Name", ""),
            start=task.findtext("{*}Start", "")[:10],
            finish=task.findtext("{*}Finish", "")[:10],
        )
        old = task.find("{*}PhysicalPercentComplete")
        row["prior_physical"] = None if old is None else old.text
        row["xml_value"] = None
        value = row["estimate_pct"]
        if quality is not None:
            value = row["joint_pct"]
            reason = "eligible"
            if not quality["passed"]:
                reason = "metric_unverified"
            elif value is None or value < 0.5:
                reason = "insufficient_consensus"
            elif old is not None and float(old.text or 0) > value:
                reason = "preserve_prior"
            row["decision"] = reason
            if reason != "eligible":
                continue
        if value is None:
            continue
        if task.findtext("{*}Summary") in ("1", "true"):
            raise ValueError("Mapping must use leaf tasks")
        if old is None:
            old = ET.Element("{" + ns + "}PhysicalPercentComplete")
            pos = next(
                (
                    i
                    for i, t in enumerate(task)
                    if t.tag.split("}")[-1]
                    in {
                        "EarnedValueMethod",
                        "PredecessorLink",
                        "ActualWorkProtected",
                        "ActualOvertimeWorkProtected",
                        "ExtendedAttribute",
                        "Baseline",
                        "OutlineCode",
                        "TimephasedData",
                    }
                ),
                len(task),
            )
            task.insert(pos, old)
        row["xml_value"] = math.floor(value + 0.5)
        old.text = str(row["xml_value"])
    if done != set(results):
        raise ValueError("missing MSP task IDs")
    title = tree.find("{*}Title")
    if title is not None:
        title.text = "VLM PROVISIONAL | " + (title.text or "")
    tree.write(dest, encoding="utf-8", xml_declaration=True)
