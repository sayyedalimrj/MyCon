"""Complete-pair statistics; no dropping failures from registration counts."""

from pathlib import Path
import pandas as pd, json


def summarize(root):
    s = pd.read_csv(root / "scores.csv")
    c = pd.read_csv(root / "common.csv")
    a = pd.read_csv(root / "attitude.csv")
    s["run"] = s.scene + "_" + s.start.astype(str) + "_" + s.engine
    c["run"] = c.scene + "_" + c.start.astype(str) + "_" + c.method
    rows = []
    groups = {
        "external": ["desk2", "plant", "teddy"],
        "replication": ["xyz", "360", "rpy", "floor"],
    }
    for name, scenes in groups.items():
        g = s[s.scene.isin(scenes)]
        for engine, h in g.groupby("engine"):
            valid = h[h.run.isin(c.run)]
            k = c[c.run.isin(valid.run)]
            z = a[a.run.isin(valid.run) & (a.method == "attitude")]
            attitude_base = valid[valid.run.isin(z.run)]
            accepted = valid.dropna(subset=["gated_mae_m"])
            rows.append(
                dict(
                    group=name,
                    method=engine,
                    n=len(h),
                    registered=h.registered.sum(),
                    paired=len(valid),
                    orientation_n=len(z),
                    centres_same_f1=attitude_base.f1.mean(),
                    centres_same_mae=attitude_base.mae_m.mean(),
                    centres_same_rmse=attitude_base.rmse_m.mean(),
                    pixels=k.common_pixels.sum(),
                    depth_mae=k.mae_m.mean(),
                    depth_rmse=k.rmse_m.mean(),
                    time_s=valid.elapsed.mean(),
                    peak_mib=h.peak_mib.max(),
                    **{
                        col: valid[col].mean()
                        for col in [
                            "coverage_px",
                            "density_ratio",
                            "precision",
                            "recall",
                            "f1",
                            "mae_m",
                            "rmse_m",
                            "single_mae_m",
                            "average_mae_m",
                            "gated_mae_m",
                            "single_rmse_m",
                            "average_rmse_m",
                            "gated_rmse_m",
                        ]
                    },
                    mean_voxels=valid.n.mean(),
                    accepted=len(accepted),
                    single_same=accepted.single_mae_m.mean(),
                    average_same=accepted.average_mae_m.mean(),
                    orientation_f1=z.f1.mean(),
                    orientation_mae=z.mae_m.mean(),
                    orientation_rmse=z.rmse_m.mean(),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(root / "summary.csv", index=False)
    print(result.T.round(5))


def clip(root):
    logs = [json.load(open(root / f"{x}.json")) for x in ("da3", "sfm")]
    if not all(a["hashes"] == b["hashes"] for a, b in zip(*logs, strict=True)):
        raise ValueError("unmatched clip")
    df = pd.DataFrame([r for l in logs for r in l]).drop(columns="hashes")
    df.to_csv(root / "comparison.csv", index=False)
    print(df)


if __name__ == "__main__":
    summarize(Path("out/dense"))
    if Path("out/clip/da3.json").exists():
        clip(Path("out/clip"))
