from evaluate_dense import Path, json, np, align, interp1d, csv, cv


def matched():
    out = Path("out/dense")
    rows = []
    for f in sorted(out.glob("*_sfm.json")):
        r = json.loads(f.read_text())
        name = r["scene"]
        if name == "desk":
            continue
        prefix = f.stem[:-3]
        meta = [
            json.loads((out / (prefix + k + ".json")).read_text())
            for k in ("sfm", "da3")
        ]
        if not all(v["registered"] == 12 for v in meta):
            continue
        assert meta[0]["hashes"] == meta[1]["hashes"]
        folder = Path("data") / name
        a, b = [np.load(out / (prefix + k + ".npz")) for k in ("sfm", "da3")]
        assert np.array_equal(a["ids"], b["ids"])
        gt = np.loadtxt(folder / "groundtruth.txt")
        ts = [float(Path(v).stem) for v in r["frames"]]
        ref = interp1d(gt[:, 0], gt[:, 1:4], axis=0)(ts)
        depths = sorted((folder / "depth").glob("*.png"))
        dt = np.array([float(i.stem) for i in depths])
        h, w = a["D"].shape[1:]
        v, u = np.indices((h, w))
        px = np.rint((u + 0.5) * 640 / w - 0.5).astype(int)
        py = np.rint((v + 0.5) * 480 / h - 0.5).astype(int)
        for alg, q in [("sfm", a), ("da3", b)]:
            s = align(q, ref, 6)[0]
            diff = []
            for i in range(6, 12):
                j = abs(dt - ts[i]).argmin()
                if abs(dt[j] - ts[i]) > 0.035:
                    continue
                z = cv.imread(str(depths[j]), -1)[py, px] / 5000
                valid = a["mask"][i] & b["mask"][i] & (z >= 0.3) & (z <= 5)
                diff.extend((s * q["D"][i][valid] - z[valid]).tolist())
            rows.append(
                dict(
                    scene=name,
                    start=r["start"],
                    method=alg,
                    common_pixels=len(diff),
                    mae_m=np.mean(np.abs(diff)),
                    rmse_m=np.sqrt(np.mean(np.square(diff))),
                )
            )
    with open(out / "common.csv", "w") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    matched()
