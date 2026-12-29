"""Assess assignment coverage, small-part errors and change. Never write a completion value."""

import csv, xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict
from scan import table
from score import metrics


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def link(records, products):
    members = defaultdict(list)
    index = []
    for r in records:
        if r["dataset"] != "ref":
            continue
        p = products.get(r["guid"])
        codes = set(p["task"].split("|")) - {""} if p else set()
        for k in codes:
            members[r["scene"], k].append(r)
        index.append(
            dict(
                scene=r["scene"],
                guid=r["guid"],
                matched=int(p is not None),
                assigned=int(bool(codes)),
                tasks="|".join(sorted(codes)),
                prediction=r["frozen"],
                label=r["truth"],
            )
        )
    return index, members


def draft(path, tasks, members):
    ns = "http://schemas.microsoft.com/project"
    root = ET.Element("Project", xmlns=ns)

    def text(parent, key, s):
        ET.SubElement(parent, key).text = str(s)

    text(root, "Name", "ReStage | verification only | no progress update")
    attrs = ET.SubElement(root, "ExtendedAttributes")
    field = ET.SubElement(attrs, "ExtendedAttribute")
    text(field, "FieldID", 188743767)
    text(field, "FieldName", "Number1")
    text(field, "Alias", "Matched geometry percent")
    group = ET.SubElement(root, "Tasks")
    for i, t in enumerate(tasks, 1):
        item = ET.SubElement(group, "Task")
        text(item, "UID", i)
        text(item, "ID", i)
        text(item, "Name", t["task"] + " " + t["name"])
        seen = sorted((s, v) for (s, k), v in members.items() if k == t["task"])
        msg = (
            "Review only. IFC GUID "
            + t["uid"]
            + ". IFC finish "
            + (t["finish"] or "unknown")
            + ". "
        )
        if seen:
            s, v = seen[-1]
            count = sum(int(a["frozen"]) for a in v)
            msg += f"Last indexed scene {s}, geometry {count}/{len(v)} within assigned sample. Aliased tasks can overlap."
        text(item, "Notes", msg)
        if seen:
            a = ET.SubElement(item, "ExtendedAttribute")
            text(a, "FieldID", 188743767)
            text(a, "Value", round(100 * count / len(v), 4))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def run(folder):
    records = read(folder / "transfer.csv")
    prod = {r["guid"]: r for r in read(folder / "products.csv")}
    idx, m = link(records, prod)
    table(folder / "links.csv", idx)
    rows = []
    for (s, k), v in sorted(m.items()):
        rows.append(
            dict(
                scene=s,
                task=k,
                matched=len(v),
                reference=sum(int(a["truth"]) for a in v),
                predicted=sum(int(a["frozen"]) for a in v),
            )
        )
    table(folder / "task_sample.csv", rows)
    draft(folder / "Review.xml", read(folder / "tasks.csv"), m)
    bysize = []
    change = []
    for group in sorted(set(r["split"] for r in records)):
        sub = [r for r in records if r["split"] == group]
        for risk in ("0", "1"):
            items = [r for r in sub if r["review"] == risk]
            if items:
                bysize.append(
                    dict(
                        split=group,
                        small=risk,
                        **metrics(
                            [int(a["truth"]) for a in items],
                            [int(a["frozen"]) for a in items],
                        ),
                    )
                )
        scans = sorted({a["scene"] for a in sub})
        for s1, s2 in zip(scans, scans[1:]):

            def index(s):
                return {r["guid"]: r for r in sub if r["scene"] == s}

            x, y = index(s1), index(s2)
            if x.keys() != y.keys() or {a["phase"] for a in x.values()} != {
                a["phase"] for a in y.values()
            }:
                continue
            for method in ("initial", "frozen", "size_gate", "forward", "leave_out"):
                if any(not i[method] for i in list(x.values()) + list(y.values())):
                    continue

                def delta(k):
                    return sum(int(y[g][k]) - int(x[g][k]) for g in x)

                ref, pred = delta("truth"), delta(method)
                change.append(
                    dict(
                        split=group,
                        start=s1,
                        end=s2,
                        method=method,
                        n=len(x),
                        reference_delta=ref,
                        predicted_delta=pred,
                        error_pp=100 * (pred - ref) / len(x),
                        reversal=int(pred * ref < 0),
                        writeback="blocked",
                    )
                )
    table(folder / "size.csv", bysize)
    table(folder / "change.csv", change)


if __name__ == "__main__":
    run(Path("results"))
