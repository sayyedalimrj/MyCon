"""One-command R8 post-reconstruction pipeline for the two Room 13 parts."""

from pathlib import Path
import argparse, hashlib, os, sys, subprocess, json, zipfile
from monitor import run, write, dashboard, need
from review import export
from display import viewer
from visual import inspect, estimate

HERE = Path(__file__).resolve().parent


def finish(root, out, model=None, review=None):
    viewer(root, out)
    plans, elements, maps = run(root, out, True)
    spatial = (root / "poses.json").is_file()
    if spatial:
        from locate import assess

        evidence = assess(root, out, model)
        for elem in elements:
            elem.update(evidence["elements"][elem["ifc_global_id"]])
        write(out / "elements.csv", elements)
    else:
        evidence = inspect(root, out, model)
    reg = json.loads((out / "registration.json").read_text())
    evidence["control"] = reg["control_pass"]
    checks = {}
    for row in plans:
        key = row["activity_id"]
        v = estimate(key, evidence["observations"].get(key, []), row["near_100mm_pct"])
        if spatial:
            row.update(evidence["summary"][key])
            v = row["supported_pct"]
        row["screen_pct"] = v
        row["delta_pp"] = round(row["near_100mm_pct"] - row["raw_100mm_pct"], 2)
        checks[key] = v
    write(out / "activities.csv", plans)
    from review import screening

    screening(root, checks, out / "Room13_R8_Screening.xml")
    evidence["xml"] = (out / "Room13_R8_Screening.xml").read_text(encoding="utf-8")
    dashboard(out, plans, elements, maps, evidence, True)
    if review:
        export(
            root, json.loads(review.read_text(encoding="utf-8")), out / "Reviewed.xml"
        )
    manifest = {}
    for f in [
        *root.glob("*.ply"),
        root / "Room13_DXF.ifc",
        root / "Room13_R3.xml",
        root / "schedule.csv",
        root / "mapping.csv",
        root / "observations.json",
        root / "solids.json",
        root / "drawing.json",
        root / "anchor_points.csv",
        root / "frame_index.csv",
        root / "poses.json",
        root / "crop_reviews.json",
    ]:
        if f.is_file():
            manifest[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(
        out / "Room13_R8_Audit.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for name in [
            "Room13_R8_Merged_m.ply",
            "merged_index.npy",
            "registration.json",
            "M.npy",
            "H.npy",
            "inputs.json",
            "display_qc.json",
            "activities.csv",
            "elements.csv",
            "visual.json",
            "evidence.jpg",
            "Room13_R8_Screening.xml",
            "Dashboard.html",
        ]:
            z.write(out / name, name)
        if spatial:
            z.write(out / "links.json", "links.json")
        if review:
            z.write(out / "Reviewed.xml", "Reviewed.xml")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ollama", help="local vision model tag")
    parser.add_argument("--review", type=Path)
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="Fresh local Qwen + CLIP with spatial links. No review input",
    )
    a = parser.parse_args()
    root = a.case.resolve()
    out = a.out.resolve()
    need(not out.exists() or not any(out.iterdir()), "Use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    dims = json.loads((root / "drawing.json").read_text())["model_m"]
    need(dims["width"] == 2.9 and dims["length"] == 4.105, "Room 13 only")
    for step in ["reg", "clean", "fit", "images"]:
        print("R8 /", step, flush=True)
        subprocess.run(
            [sys.executable, str(HERE / (step + ".py"))],
            cwd=out,
            env=dict(os.environ, R8_CASE=str(root), OPENBLAS_NUM_THREADS="1"),
            check=True,
        )
    if a.vlm:
        if a.review or a.ollama:
            raise ValueError("Use --vlm alone for the model-only experiment")
        from locate import locate

        viewer(root, out)
        locate(root, out)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pipeline.vision_progress.local",
                "--r8",
                str(root),
                str(out),
                "--out",
                str(out / "model"),
                "--msp",
                str(root / "Room13_R3.xml"),
                "--field",
                "188743731",
                "--min-gap",
                "45",
                "--cache",
                str(out.parent / ".vision-cache"),
            ],
            cwd=HERE.parents[1],
            check=True,
        )
    else:
        finish(root, out, a.ollama, a.review)
    for f in ["final.npz", "work.npz"]:
        (out / f).unlink()
    print(out / ("model/Dashboard.html" if a.vlm else "Dashboard.html"))


if __name__ == "__main__":
    main()
