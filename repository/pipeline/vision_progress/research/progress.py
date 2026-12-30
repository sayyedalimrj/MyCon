"""Non-destructive schedule and BIM review for model-based progress estimation."""

from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd, numpy as np
import json
from datetime import date

NS = "{http://schemas.microsoft.com/project}"
ET.register_namespace("", NS[1:-1])
F = "188743769"


def xml(src, dest, values, alias):
    if Path(src).resolve() == Path(dest).resolve():
        raise ValueError("use a review copy")
    r = ET.parse(src).getroot()
    if any(v.text == F for v in r.iter(NS + "FieldID")):
        raise ValueError("Number3 occupied")

    def add(p, values):
        e = ET.SubElement(p, NS + "ExtendedAttribute")
        for k, v in values.items():
            ET.SubElement(e, NS + k).text = str(v)

    def tasks(r):
        seen = set()
        for t in r.find(NS + "Tasks"):
            codes = [
                x.findtext(NS + "Value")
                for x in t.findall(NS + "ExtendedAttribute")
                if x.findtext(NS + "FieldID") == "188743731"
            ]
            if not codes:
                continue
            (code,) = codes
            if code in seen:
                raise ValueError("duplicate task")
            seen.add(code)
            yield code, t

    original = ET.tostring(r)
    vals = {k: round(v, 8) for k, v in values.items() if pd.notna(v)}
    if not all(0 <= v <= 100 for v in vals.values()):
        raise ValueError("percentage")
    add(
        r.find(NS + "ExtendedAttributes"),
        dict(FieldID=F, FieldName="Number3", Alias=alias),
    )
    for code, t in tasks(r):
        if code in vals:
            add(t, dict(FieldID=F, Value=vals[code]))
    b = ET.fromstring(ET.tostring(r))
    got = {}

    def pop(t):
        for e in t.findall(NS + "ExtendedAttribute"):
            if e.findtext(NS + "FieldID") == F:
                t.remove(e)
                return e

    if pop(b.find(NS + "ExtendedAttributes")).findtext(NS + "Alias") != alias:
        raise ValueError("alias")
    for k, t in tasks(b):
        e = pop(t)
        if e is not None:
            got[k] = float(e.findtext(NS + "Value"))
    if original != ET.tostring(b) or vals != got:
        raise ValueError("round trip failed")
    ET.ElementTree(r).write(dest, encoding="utf-8", xml_declaration=True)
    if ET.tostring(ET.parse(dest).getroot()) != ET.tostring(r):
        raise ValueError("disk mismatch")
    return len(got)


def paint(src, out, parts):
    import ifcopenshell as ifc
    from ifcopenshell.api.pset import edit_pset, add_pset

    if Path(src).resolve() == Path(out).resolve():
        raise ValueError("copy only")
    f = ifc.open(str(src))
    for guid, (status, props) in parts.items():
        obj = f.by_guid(guid)
        rgb = {
            "insufficient": (0.65, 0.7, 0.74),
            "disagree": (0.96, 0.57, 0.13),
            "candidate": (0.8, 0.12, 0.19),
            "within_screen": (0.04, 0.62, 0.56),
            "behind": (0.8, 0.15, 0.23),
            "on_plan": (0.02, 0.56, 0.45),
            "ahead": (0.16, 0.42, 0.8),
        }[status]
        col = f.create_entity("IfcColourRgb", None, *rgb)
        st = f.create_entity(
            "IfcSurfaceStyle",
            status,
            "BOTH",
            [f.create_entity("IfcSurfaceStyleShading", col, 0.0)],
        )
        for rep in obj.Representation.Representations:
            for item in rep.Items:
                if item.StyledByItem:
                    item.StyledByItem[0].Styles = [st]
                else:
                    f.create_entity("IfcStyledItem", item, [st], status)
        edit_pset(
            f,
            pset=add_pset(f, product=obj, name="MyCON_Review"),
            properties={"Status": status, **props},
        )
    f.write(str(out))
    check = ifc.open(str(out))
    from ifcopenshell.util.element import get_pset

    for g, (s, _) in parts.items():
        if get_pset(check.by_guid(g), "MyCON_Review")["Status"] != s:
            raise ValueError(g)


def audit_field(df):
    if df.guid.duplicated().any() or not (df.design > 0).all():
        raise ValueError("invalid design")
    if (
        not (df.weight > 0).all()
        or abs(df.groupby("activity").weight.first().sum() - 100) > 1e-6
        or (df.groupby("activity")[["weight", "unit"]].nunique() != 1).any().any()
    ):
        raise ValueError("invalid activity basis")
    if not np.isfinite(df[["design", "weight"]].to_numpy(float)).all():
        raise ValueError("finite design required")
    for k in ["basis_id", "record_id", "approved_by", "activity", "guid", "unit"]:
        if not df[k].fillna("").astype(str).str.strip().ne("").all():
            raise ValueError(k)
    if df.basis_id.nunique() != 1 or df.basis_id.iloc[0] == "SIM-R1":
        raise ValueError("approved basis required")
    if not (df.done.between(0, df.design) & df.reference.between(0, df.design)).all():
        raise ValueError("missing or invalid quantity")
    z = df.groupby("activity").agg(
        {"design": "sum", "weight": "first", "done": "sum", "reference": "sum"}
    )
    for k in ["done", "reference"]:
        z[k + "_pct"] = 100 * z[k] / z.design
    err = z.done_pct - z.reference_pct
    return z, dict(
        mae_pp=abs(err).mean(),
        rmse_pp=np.sqrt((err**2).mean()),
        estimate_pct=z.done_pct @ z.weight / 100,
        reference_pct=z.reference_pct @ z.weight / 100,
    )


def run():
    O = Path("out/progress")
    O.mkdir(exist_ok=True, parents=True)
    case = Path("kit/case")
    src = Path("kit/Room13_Detailed.ifc")
    base = Path("r5/review/study/data/baseline.xml")
    a = pd.read_csv(case / "schedule.csv").set_index("activity_id")
    m = pd.read_csv(case / "mapping.csv").set_index("ifc_global_id")
    s = pd.read_csv("out/semantic/R5_DINO/2/elements.csv").set_index("guid")
    c = pd.read_csv(Path(__file__).with_name("rules.csv")).set_index("activity")
    if not (
        m.index.is_unique
        and s.index.is_unique
        and set(m.index) == set(s.index)
        and a.index.is_unique
        and c.index.is_unique
        and set(c.index) == set(a.index) == set(m.activity_id)
        and (m.weight > 0).all()
        and (s.loc[m.index].activity == m.activity_id).all()
    ):
        raise ValueError("unmapped or duplicate")
    q = (
        m.rename(columns=dict(activity_id="activity", weight="design"))
        .join(c, on="activity")
        .join(a.activity_weight.rename("weight"), on="activity")
    )
    q.index.name = "guid"
    q.assign(
        basis_id="SIM-R1", record_id="", approved_by="", done="", reference=""
    ).to_csv(O / "field.csv")
    w = pd.read_csv("out/geometry/walls.csv").set_index("guid")
    parts = {}
    evid = {}
    for g, r in q.iterrows():
        props = {
            "Task": r.activity,
            "Unit": r.unit,
            "ScenarioQuantity": float(r.design),
            "EvidenceRule": r.rule,
        }
        status = "insufficient"
        if g in w.index:
            status = w.loc[g].status
            props.update(
                {
                    k: float(v)
                    for k, v in w.loc[g].items()
                    if k != "status" and pd.notna(v)
                }
            )
        parts[g] = status, props
    paint(src, O / "R8_repeatability.ifc", parts)
    for k, x in s.groupby("activity"):
        evid[k] = (
            100 * x.supported_m2.sum() / x.design_m2.sum()
            if x.mapped.all() and x.supported_m2.sum() > 0
            else None
        )
    audit = {
        "R8": xml(
            base, O / "R8_evidence.xml", evid, "R8 visual support % (review only)"
        )
    }
    gt = pd.read_csv("out/time/score.csv").set_index(["stage", "kind"])
    rows = []
    for t, d in enumerate([17, 18, 20, 21, 22]):
        stage = f"T{t}"
        z = json.load(open("out/time/" + stage + ".json"))
        stamp = date(2026, 10, d)
        staged = {}
        values = {}
        if not set(z) <= set(m.index):
            raise ValueError("orphan GUID")
        for k, x in q.groupby("activity"):
            r = a.loc[k]
            start = date.fromisoformat(r.planned_start_iso)
            end = date.fromisoformat(r.planned_finish_iso)
            plan = float(np.clip((stamp - start) / (end - start), 0, 1) * 100)
            pred = ref = None
            if set(x.index) <= set(z):
                (kind,) = {z[g]["kind"] for g in x.index}
                if kind != c.loc[k, "channel"]:
                    raise ValueError(kind)
                if not np.isclose(gt.loc[(stage, kind), "design"], x.design.sum()):
                    raise ValueError(k)
                ref = 100 * gt.loc[(stage, kind), "actual_sim"] / x.design.sum()
                vs = [z[g]["quantity"] for g in x.index]
                if None not in vs:
                    pred = 100 * sum(vs) / x.design.sum()
                values[k] = pred
            rows.append(
                dict(
                    stage=stage,
                    date=stamp,
                    activity=k,
                    unit=c.loc[k, "unit"],
                    design=x.design.sum(),
                    weight=r.activity_weight,
                    plan_pct=plan,
                    supported_pct=pred,
                    synthetic_pct=ref,
                    gap_pp=None if pred is None else pred - plan,
                )
            )
            for g in x.index:
                p = {"Task": k, "Simulated": True, "PlannedPct": plan}
                status = "insufficient"
                if g in z and z[g]["quantity"] is not None and z[g]["visible"] > 0:
                    v = float(100 * z[g]["quantity"] / x.loc[g].design)
                    if not 0 <= v <= 100.0001:
                        raise ValueError(g)
                    p.update(
                        SupportPct=v,
                        SupportMinusPlanPP=v - plan,
                        UnresolvedM2=z[g]["unresolved"],
                    )
                    status = (
                        "behind"
                        if v < plan - 0.01
                        else "ahead"
                        if v > plan + 0.01
                        else "on_plan"
                    )
                staged[g] = status, p
        paint(src, O / (stage + ".ifc"), staged)
        audit[stage] = xml(
            base, O / (stage + ".xml"), values, stage + " simulated visual change %"
        )
    df = pd.DataFrame(rows)
    df.to_csv(O / "schedule.csv", index=False)
    summary = []
    for k, x in df.dropna(subset=["synthetic_pct"]).groupby("stage"):
        summary.append(
            dict(
                stage=k,
                **{
                    v: float(np.sum(x[v] * x.weight) / 100)
                    if x[v].notna().all()
                    else None
                    for v in ["plan_pct", "supported_pct", "synthetic_pct"]
                },
            )
        )
    pd.DataFrame(summary).to_csv(O / "contribution.csv", index=False)
    (O / "audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        run()
    else:
        z, s = audit_field(pd.read_csv(sys.argv[1]))
        print(z, s)
        if len(sys.argv) == 4:
            xml(
                sys.argv[2],
                sys.argv[3],
                z.done_pct.to_dict(),
                "Reviewed physical quantities %",
            )
