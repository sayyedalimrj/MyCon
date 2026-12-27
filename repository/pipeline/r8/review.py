"""Write reviewed physical quantities to MSP Number3, preserving duration progress."""

import argparse, json, datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from monitor import schedule, need

NS = "http://schemas.microsoft.com/project"
ET.register_namespace("", NS)


def add(parent, values):
    n = ET.SubElement(parent, "{" + NS + "}ExtendedAttribute")
    for key, val in values.items():
        ET.SubElement(n, "{" + NS + "}" + key).text = str(val)
    return n


def export(root, review, dest):
    plans = schedule(root)
    need(
        review["baseline"] == "SIM-R1"
        and set(review["percent"]) == {p["activity_id"] for p in plans},
        "wrong baseline or activity list",
    )
    day = datetime.date.fromisoformat(review["date"])
    tree = ET.parse(root / "Room13_R3.xml")
    attrs = tree.find("{*}ExtendedAttributes")
    need(
        all(n.text != "188743769" for n in tree.findall(".//{*}FieldID")),
        "Number3 already used",
    )
    add(attrs, dict(FieldID=188743769, FieldName="Number3", Alias=f"Physical % {day}"))
    for t in tree.findall(".//{*}Task"):
        fields = t.findall("{*}ExtendedAttribute")
        key = next(
            a.findtext("{*}Value")
            for a in fields
            if a.findtext("{*}FieldID") == "188743731"
        )
        v = review["percent"][key]
        if v is None:
            continue
        need(type(v) in (float, int) and 0 <= v <= 100, "invalid percent")
        n = add(t, dict(FieldID=188743769, Value=v))
        t.remove(n)
        t.insert(list(t).index(fields[-1]) + 1, n)
    ET.indent(tree)
    with dest.open("xb") as f:
        tree.write(f, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    export(a.case, json.loads(a.review.read_text()), a.output)


def screening(root, checks, dest):
    """Write a separate candidate field. Always preserve approved scheduling data."""
    tree = ET.parse(root / "Room13_R3.xml")
    attrs = tree.find("{*}ExtendedAttributes")
    need(
        all(n.text != "188743770" for n in tree.findall(".//{*}FieldID")),
        "Number4 occupied",
    )
    add(
        attrs,
        dict(
            FieldID=188743770, FieldName="Number4", Alias="R8 evidence % (unverified)"
        ),
    )
    for t in tree.findall(".//{*}Task"):
        fields = t.findall("{*}ExtendedAttribute")
        key = next(
            a.findtext("{*}Value")
            for a in fields
            if a.findtext("{*}FieldID") == "188743731"
        )
        if checks[key] is None:
            continue
        n = add(t, dict(FieldID=188743770, Value=checks[key]))
        t.remove(n)
        t.insert(list(t).index(fields[-1]) + 1, n)
    ET.indent(tree)
    with dest.open("xb") as f:
        tree.write(f, encoding="utf-8", xml_declaration=True)
