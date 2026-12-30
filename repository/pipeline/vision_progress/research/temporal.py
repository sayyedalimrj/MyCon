"""Fixed sensor per series, constant panel of annotated GUIDs, explicit transition errors."""

from pathlib import Path
import zipfile
import pandas as pd, numpy as np, json


def benchmark():
    out = Path("out/progress")
    out.mkdir(exist_ok=True, parents=True)
    t = pd.read_csv("r3/results/transfer.csv")
    series = [
        ("ref_laser", "ref", "fast", [3, 4, 5]),
        ("uc1_laser", "ioc", "uc", list(range(1, 8))),
        ("uc2_photos", "ioc", "uc", [8, 9, 11, 12, 14]),
        ("uc3_laser", "ioc", "uc", [16, 17, 19]),
    ]
    rows = []
    stats = []
    ablation = []
    for title, key, folder, seq in series:
        panels = []
        for i in seq:
            name = f"scene_{i:03d}"
            d = json.load(open(f"r3/{folder}/{name}.json"))
            data = t[(t.scene == name) & (t.dataset == key)].set_index("guid")
            if not data.index.is_unique or not len(data):
                raise ValueError(name)
            obs = {x["guid"]: x["dist"][-2] for x in d["rows"]}
            support = np.array([obs[g] for g in data.index])
            assert np.allclose(data.support, support)
            data["est"] = (support >= 0.5).astype(int)
            assert (data.est == data.frozen).all()
            # Reopen the original evaluation labels, not just historical scores.
            with zipfile.ZipFile(
                f"r3/labels/{folder if folder == 'uc' else 'ref'}_labels.zip"
            ) as arc:
                (path,) = [
                    f
                    for f in arc.namelist()
                    if "/progress_tracking/" in f
                    and f.endswith("/" + name + "_object_verification_labels.json")
                ]
                labels = {
                    Path(a["reference_file"].replace(chr(92), "/")).stem: int(
                        a["ground_truth_class_object_verification"]
                    )
                    for a in json.loads(arc.read(path))[name]
                }
            by = {x["guid"]: x for x in d["rows"]}
            for g in data.index:
                if labels[by[g]["key"]] != data.loc[g, "truth"]:
                    raise ValueError("label mismatch")
            for k, i0 in [(50, -3), (100, -1)]:
                data[str(k)] = [int(by[g]["dist"][i0] >= 0.5) for g in data.index]
            panels.append(data)
        ids = sorted(set.intersection(*(set(df.index) for df in panels)))
        if not ids:
            raise ValueError(title)
        for i, d in zip(seq, panels):
            x = d.loc[ids]
            rows.append(
                dict(
                    series=title,
                    scene=i,
                    n=len(x),
                    truth=int(x.truth.sum()),
                    estimate=int(x.est.sum()),
                    error_pp=100 * (x.est - x.truth).mean(),
                )
            )
        for j in range(1, len(seq)):
            a, b = [d.loc[ids] for d in panels[j - 1 : j + 1]]
            truth = b.truth - a.truth
            pred = b.est - a.est
            # A proposed addition must remain positive across a geometric tolerance band.
            # Previously present objects are never auto-deleted on loss of visibility.
            for method, proposed in [
                ("fixed", pred == 1),
                ("stable", (a["100"] == 0) & (b["50"] == 1)),
            ]:
                ablation.append(
                    dict(
                        series=title,
                        start=seq[j - 1],
                        end=seq[j],
                        method=method,
                        n=len(ids),
                        tp=int(((truth == 1) & proposed).sum()),
                        fp=int(((truth != 1) & proposed).sum()),
                        fn=int(((truth == 1) & ~proposed).sum()),
                        review_loss=int((pred < 0).sum()),
                    )
                )
            stats.append(
                dict(
                    series=title,
                    start=seq[j - 1],
                    end=seq[j],
                    n=len(ids),
                    true_delta=truth.sum(),
                    estimated_delta=pred.sum(),
                    error_pp=100 * (pred - truth).mean(),
                    add_tp=((truth == 1) & (pred == 1)).sum(),
                    add_fp=((truth != 1) & (pred == 1)).sum(),
                    add_fn=((truth == 1) & (pred != 1)).sum(),
                    false_losses=((truth != -1) & (pred == -1)).sum(),
                )
            )
    a = pd.DataFrame(ablation)
    a.to_csv(out / "stable.csv", index=False)
    print(
        a[~a.series.str.startswith("ref")].groupby("method")[["tp", "fp", "fn"]].sum()
    )
    pd.DataFrame(rows).to_csv(out / "panels.csv", index=False)
    df = pd.DataFrame(stats)
    df.to_csv(out / "changes.csv", index=False)
    for title, x in df.groupby("series"):
        print(title, len(x), abs(x.error_pp).mean(), np.sqrt(np.mean(x.error_pp**2)))
    x = df[~df.series.str.startswith("ref")]
    print(
        "external",
        len(x),
        abs(x.error_pp).mean(),
        np.sqrt(np.mean(x.error_pp**2)),
        x.iloc[:, 7:].sum().to_list(),
    )


def prompts():
    Path("out/semantic").mkdir(exist_ok=True, parents=True)
    df = pd.read_csv("vlm/combined/frame_results.csv").drop_duplicates("sha256")
    records = []
    for field in ["description_first_label", "clip"]:
        mask = (df.label != "unknown") & (df[field] != "unknown")
        records.append(
            dict(
                compare=field,
                n=len(df),
                agreement=int(df.label.eq(df[field]).sum()),
                known=int(mask.sum()),
                known_agree=int((df.label.eq(df[field]) & mask).sum()),
            )
        )
    pd.DataFrame(records).to_csv("out/semantic/prompt_agreement.csv", index=False)


if __name__ == "__main__":
    prompts()
    benchmark()
