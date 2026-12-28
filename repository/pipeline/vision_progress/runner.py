"""Public entry point. Project-specific choices live in inputs."""

from pathlib import Path
import argparse, base64, json
from .models import digest
from .inference import classify, vocabulary
from .io_tools import frames, project, from_r8, write_json, save
from .measure import measure, msp


def run(a):
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new report directory")
    out.mkdir(parents=True, exist_ok=True)
    classes = vocabulary(a.classes)
    rules = json.loads(a.rules.read_text(encoding="utf-8"))
    if any(
        not isinstance(v, list) or any(t not in classes or t == "unknown" for t in v)
        for v in rules.values()
    ):
        raise ValueError("Invalid material rules")
    gallery = []
    if a.r8:
        if a.video or a.manifest:
            raise ValueError("Use either video or R8")
        case, geo = a.r8
        meta, links = from_r8(case, geo)
        folder = geo / "crops"
    elif a.video:
        folder = out / "frames"
        folder.mkdir()
        if a.manifest:
            meta, links = project(a.video, a.manifest, folder)
        else:
            if a.msp:
                raise ValueError("MSP needs calibrated element links")
            meta, links = {}, []
            gallery = frames(a.video, folder, a.seconds)
    else:
        raise ValueError("Input required")
    files = sorted({folder / r["file"] for r in links + gallery})
    if not files:
        raise ValueError("No usable visual evidence")
    result = classify(files, classes, a.port, a.model_id, a.cache, a.clip, a.workers)
    if a.compare_prompts:
        defined = classify(
            files,
            classes,
            a.port,
            a.model_id,
            a.cache,
            None,
            a.workers,
            definitions=True,
        )
        result = join_passes(defined, result)
    produce(
        out,
        meta,
        links,
        result,
        classes,
        rules,
        folder,
        a.msp,
        a.field,
        a.min_gap,
        gallery,
        a.checks,
    )
    print(out / "Dashboard.html")


def join_passes(defined, descriptive):
    if set(defined) != set(descriptive):
        raise ValueError("Mismatched crops")
    combined = {}
    for k, r in defined.items():
        other = descriptive[k].copy()
        if r["sha256"] != other["sha256"] or r["model"] != other["model"]:
            raise ValueError("Mismatched images or models")
        combined[k] = dict(r, descriptive=other)
        if "clip" in other:
            combined[k]["clip"] = other.pop("clip")
    return combined


def produce(
    out,
    meta,
    links,
    result,
    classes,
    rules,
    folder,
    schedule,
    field,
    gap,
    gallery,
    checks=None,
    comparison_rows=None,
):
    if gap < 1:
        raise ValueError("min-gap must be positive")
    if any(digest((folder / k).read_bytes()) != r["sha256"] for k, r in result.items()):
        raise ValueError("Image changed")
    write_json(out / "predictions.json", result)
    write_json(out / "links.json", links)
    write_json(out / "policy.json", dict(rules=rules, classes=classes, min_gap=gap))
    if meta:
        write_json(out / "quantities.json", meta)
    elems, tasks = measure(meta, links, result, rules, classes, gap)
    if tasks and result and all("clip" in r for r in result.values()):
        # Apply the same geometry and rules, switching ONLY the label source.
        comparison = {
            k: dict(label=r["clip"]["label"], sha256=r["sha256"])
            for k, r in result.items()
        }
        _, secondary = measure(meta, links, comparison, rules, classes, gap)
        for key, row in tasks.items():
            files = {f for e in elems if e["activity"] == key for f in e["files"]}
            row["clip_pct"] = secondary[key]["estimate_pct"]
            row["compared"] = len(files)
            row["agreed"] = sum(
                result[f]["label"] == comparison[f]["label"] for f in files
            )
    paired_prompts = bool(result) and all("descriptive" in r for r in result.values())
    if paired_prompts and tasks:
        alt = {k: r["descriptive"] for k, r in result.items()}
        _, alternative = measure(meta, links, alt, rules, classes, gap)
        for key, row in tasks.items():
            row["description_first_pct"] = alternative[key]["estimate_pct"]
    from .control import control

    quality = control(checks)
    write_json(out / "quality.json", quality)
    comparison_rows = comparison_rows or []
    if comparison_rows:
        rows_by_file = {r["file"]: r for r in comparison_rows}
        if (
            len(rows_by_file) != len(comparison_rows)
            or set(rows_by_file) != set(result)
            or any(rows_by_file[f]["sha256"] != r["sha256"] for f, r in result.items())
        ):
            raise ValueError("Mismatched benchmark")
        holdout = {
            k: dict(label=rows_by_file[k]["nearest"], sha256=r["sha256"])
            for k, r in result.items()
        }
        _, trial = measure(meta, links, holdout, rules, classes, gap)
        for k, r in tasks.items():
            r["trial_pct"] = trial[k]["estimate_pct"]
    if schedule:
        msp(
            schedule,
            out / "VLM_Exploratory.xml",
            {k: dict(r) for k, r in tasks.items()},
            field,
        )
        msp(schedule, out / "VLM_Estimate.xml", tasks, field, quality)
    if elems:
        save(out / "elements.csv", [dict(x, files=";".join(x["files"])) for x in elems])
        save(out / "activities.csv", list(tasks.values()))
    rows = []
    for k, r in result.items():
        clip = r.get("clip", {})
        duplicate = any(
            r["cue"].casefold().strip(" .") == s.casefold().strip(" .")
            for v in classes.values()
            for s in v[1:]
        )
        rows.append(
            dict(
                file=k,
                label=r["label"],
                material=classes[r["label"]][0],
                cue=r["cue"],
                prompt_repeat=duplicate,
                description_first_label=r.get("descriptive", {}).get("label", ""),
                description_first_cue=r.get("descriptive", {}).get("cue", ""),
                clip=clip.get("label", ""),
                sha256=r["sha256"],
            )
        )
    save(out / "frame_results.csv", rows)
    if gallery:
        save(out / "timestamps.csv", gallery)
    warnings = []
    if paired_prompts:
        warnings.append(
            "برای محاسبه، برچسب Qwen با تعریف مصالح استفاده شد. اجرای دوم همان مدل ابتدا تصویر را توصیف می‌کند. اختلاف دو اجرا نشانهٔ حساسیت به پرسش است و باید بررسی شود."
        )
    if meta:
        warnings.append(
            "تطبیق دوربین و مقیاس از ورودی گرفته شده‌اند. این مرحله صحت آن‌ها را مستقلاً تأیید نمی‌کند."
        )
    weight_report = None
    if schedule and (schedule.parent / "schedule.csv").is_file():
        from .io_tools import read

        weights = read(schedule.parent / "schedule.csv")
        if any(
            "scenario"
            in (
                r.get("baseline_source", "") + r.get("activity_weight_basis", "")
            ).lower()
            for r in weights
        ):
            warnings.append(
                "این برنامه سناریوی آزمایشی است. تاریخ‌ها و وزن‌ها مبنای مصوب کارگاه نیستند."
            )
        if (
            weights
            and {"activity_id", "activity_weight"} <= weights[0].keys()
            and len(weights) == len(tasks)
            and {x["activity_id"] for x in weights} == set(tasks)
        ):
            vals = {x["activity_id"]: float(x["activity_weight"]) for x in weights}
            total = sum(vals.values())
            if total > 0 and min(vals.values()) >= 0:
                known = [k for k in tasks if tasks[k]["estimate_pct"] is not None]
                weight_report = dict(
                    identified_weight_pct=round(
                        100 * sum(vals[k] for k in known) / total, 2
                    ),
                    evidence_share_pct=round(
                        sum(vals[k] * tasks[k]["estimate_pct"] for k in known) / total,
                        2,
                    )
                    if known
                    else None,
                )
                write_json(out / "weight_summary.json", weight_report)
    package = dict(
        warnings=warnings,
        quality=quality,
        comparison=comparison_rows,
        weights=weight_report,
        elements=elems,
        tasks=list(tasks.values()),
        pred=result,
        images={
            f: base64.b64encode((folder / f).read_bytes()).decode() for f in result
        },
        gallery=gallery,
        classes=classes,
        model=next(iter(result.values()))["model"],
        program=(out / "VLM_Estimate.xml").read_text(encoding="utf8")
        if schedule
        else None,
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    (out / "Dashboard.html").write_text(
        template.replace(
            "/*PAYLOAD*/",
            json.dumps(package, ensure_ascii=False, allow_nan=False).replace(
                "<", r"\u003c"
            ),
        ),
        encoding="utf8",
    )


def main():
    p = argparse.ArgumentParser(
        description="Visual construction evidence. Pixel-only models, then spatial and schedule aggregation."
    )
    p.add_argument(
        "--compare-prompts",
        action="store_true",
        help="Run both Qwen prompts. Use definitions for the primary estimate and report the description-first sensitivity.",
    )
    p.add_argument(
        "--checks", type=Path, help="Independent registered and surveyed control points"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video", type=Path)
    p.add_argument("--r8", type=Path, nargs=2, metavar=("CASE", "RUN"))
    p.add_argument(
        "--manifest", type=Path, help="Calibrated frames and surface samples"
    )
    p.add_argument("--classes", type=Path)
    p.add_argument("--rules", type=Path, default=Path(__file__).with_name("rules.json"))
    p.add_argument("--msp", type=Path)
    p.add_argument("--field", default="UID", help="UID or an MSP task custom FieldID")
    p.add_argument("--seconds", type=float, default=2)
    p.add_argument("--min-gap", type=int, default=1)
    p.add_argument("--clip", type=Path)
    p.add_argument("--cache", type=Path, default=Path(".vision-cache"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--port", type=int, default=8189)
    p.add_argument(
        "--model-id",
        required=True,
        help="Unique model + revision identifier, part of cache key",
    )
    run(p.parse_args())
