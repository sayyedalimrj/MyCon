"""Export a separate IFC4 and MSPDI scenario from a clean mapped baseline."""

import csv
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path as P

import ifcopenshell as I
import ifcopenshell.validate as val
from ifcopenshell import geom


def rows(f):
    with open(f, encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def read(f):
    return json.load(open(f))


def export(ifc, xml, elements, schedule, out):
    out = P(out)
    out.mkdir(parents=True, exist_ok=False)
    if not __debug__:
        raise RuntimeError("Run without -O for validation")
    F = I.open(str(ifc))
    make = F.create_entity
    E = rows(elements)
    els = {v["guid"]: v for v in E}
    tasks = rows(schedule)
    T = {t["activity_id"]: t for t in tasks}
    assert (
        len(els) == len(E)
        and len(T) == len(tasks)
        and {e["activity"] for e in E} == set(T)
    )
    assert all(
        math.isfinite(float(t["activity_weight"])) and float(t["activity_weight"]) >= 0
        for t in tasks
    )
    total = sum(float(t["activity_weight"]) for t in tasks)
    summary = {}
    report = {}
    for k, t in T.items():
        subset = [r for r in E if r["activity"] == k]
        a, b = [sum(float(r[h]) for r in subset) for h in ("design_m2", "supported_m2")]
        w = 100 * float(t["activity_weight"]) / total
        assert a > 0 and w >= 0
        p = 100 * b / a if b else None
        summary[k] = dict(
            name=t["activity_name"],
            pct=p,
            weight=w,
            area=a,
            evidence=b,
            contribution=w * p / 100 if p else None,
        )
    for o in F.by_type("IfcElement") + F.by_type("IfcTask"):
        g = o.GlobalId
        r = els.get(g)
        task = o.is_a("IfcTask")
        k = o.Identification if task else r["activity"] if r else None
        q = summary[k]["pct"] if k else None
        a = float(r["design_m2"]) if r else None
        b = float(r["supported_m2"]) if r else None
        if r:
            assert 0 <= b <= a + 1e-8 and a > 0
        p = q if task else 100 * b / a if b else None
        status = (
            "Outside scope"
            if not k
            else "Insufficient evidence"
            if p is None
            else "Provisional"
        )
        color = (
            ("#56667b" if not k else "#abb7c4")
            if p is None
            else ["#ef654a", "#f7b83a", "#36b9c9", "#21c483", "#15734f"][
                sum(p >= v for v in [25, 50, 75, 99.99999])
            ]
        )
        rec = dict(
            activity=k,
            status=status,
            element_pct=p,
            activity_pct=q,
            design_m2=a,
            evidence_m2=b,
            color=color,
        )
        if not task:
            report[g] = rec
            col = make(
                "IfcColourRgb",
                None,
                *[int(color[i : i + 2], 16) / 255 for i in [1, 3, 5]],
            )
            st = make(
                "IfcSurfaceStyle",
                "Visual " + color,
                "BOTH",
                [make("IfcSurfaceStyleShading", col, 0.0)],
            )
            for rep in o.Representation.Representations:
                for it in rep.Items:
                    if it.StyledByItem:
                        it.StyledByItem[0].Styles = [st]
                        it.StyledByItem[0].Name = status
                    else:
                        make("IfcStyledItem", it, [st], status)
        attrs = [
            make(
                "IfcPropertySingleValue",
                n,
                None,
                make("IfcReal" if type(v) == float else "IfcLabel", v),
                None,
            )
            for n, v in rec.items()
            if v is not None and not (task and n == "element_pct")
        ]
        ps = make(
            "IfcPropertySet",
            I.guid.new(),
            None,
            "MyCON_VisualProgress",
            "Supported area / full design surface. Unverified.",
            attrs,
        )
        make("IfcRelDefinesByProperties", I.guid.new(), None, None, None, [o], ps)
    assert set(els) <= report.keys()
    dest = out / "MyCON_Audit.ifc"
    F.write(str(dest))
    M = I.open(str(dest))
    log = val.json_logger()
    val.validate(M, log)
    assert not log.statements, log.statements[:1]
    for o in M.by_type("IfcElement"):
        s = geom.create_shape(geom.settings(), o)
        assert len(s.geometry.verts)
    ns = "{http://schemas.microsoft.com/project}"
    ET.register_namespace("", ns[1:-1])
    root = ET.parse(xml).getroot()
    root.find(ns + "Name").text = "MyCON_Audit.xml"
    root.find(ns + "Title").text = "MyCON | برآورد تصویری آزمایشی"

    def put(parent, n, v):
        ET.SubElement(parent, ns + n).text = str(v)

    defs = root.find(ns + "ExtendedAttributes")
    assert not any(v.text == "188743769" for v in defs.iter(ns + "FieldID"))
    d = ET.SubElement(defs, ns + "ExtendedAttribute")
    put(d, "FieldID", 188743769)
    put(d, "FieldName", "Number3")
    put(d, "Alias", "Visual progress %")
    seen = set()
    for t in root.find(ns + "Tasks"):
        k = next(
            e.findtext(ns + "Value")
            for e in t.findall(ns + "ExtendedAttribute")
            if e.findtext(ns + "FieldID") == "188743731"
        )
        assert k not in seen
        seen.add(k)
        if t.find(ns + "PhysicalPercentComplete") is not None:
            raise ValueError("Expected a clean baseline without physical progress")
        p = summary[k]["pct"]
        notes = t.find(ns + "Notes")
        notes.text = (
            (notes.text or "")
            + "\n"
            + (
                "شاهد ناکافی، وضعیت نامعلوم"
                if p is None
                else f"برآورد تصویری {p:.4f}% | سهم وزنی {summary[k]['contribution']:.4f} | نیازمند کنترل میدانی"
            )
        )
        if p is not None:
            assert t.find(ns + "PhysicalPercentComplete") is None
            v = ET.Element(ns + "PhysicalPercentComplete")
            v.text = str(math.floor(p + 0.5))
            t.insert(
                next(
                    i
                    for i, e in enumerate(t)
                    if e.tag in (ns + "ExtendedAttribute", ns + "PredecessorLink")
                ),
                v,
            )
            ext = ET.SubElement(t, ns + "ExtendedAttribute")
            put(ext, "FieldID", 188743769)
            put(ext, "Value", f"{p:.8f}")
    assert seen == set(T)
    ET.indent(root)
    dest = out / "MyCON_Audit.xml"
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)
    for t in ET.parse(dest).getroot().find(ns + "Tasks"):
        fields = {
            e.findtext(ns + "FieldID"): e.findtext(ns + "Value")
            for e in t.findall(ns + "ExtendedAttribute")
        }
        p = summary[fields["188743731"]]["pct"]
        assert (
            p is None
            and "188743769" not in fields
            and t.find(ns + "PhysicalPercentComplete") is None
        ) or (
            abs(float(fields["188743769"]) - p) < 1e-7
            and int(t.findtext(ns + "PhysicalPercentComplete")) == math.floor(p + 0.5)
        )
    for name, data in [("Elements", report), ("Activities", summary)]:
        with open(out / (name + ".csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", *next(iter(data.values()))])
            for g, r in data.items():
                w.writerow([g, *r.values()])
    (out / "progress.json").write_text(
        json.dumps(
            dict(
                parts=report,
                tasks=summary,
                total=sum(r["contribution"] or 0 for r in summary.values()),
            )
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    export(*sys.argv[1:])
