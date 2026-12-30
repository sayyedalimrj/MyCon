"""Exploratory sensitivity to rotational controls on the calibration prefix only."""

from evaluate_dense import (
    Path,
    json,
    np,
    align,
    interp1d,
    csv,
    Rotation,
    Slerp,
    surface,
)


def run():
    rows = []
    for f in sorted(Path("out/dense").glob("*.json")):
        meta = json.loads(f.read_text())
        name = meta["scene"]
        if name == "desk":
            continue
        gt = np.loadtxt(Path("data") / name / "groundtruth.txt")
        ts = [float(Path(a).stem) for a in meta["frames"]]
        R = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(ts).as_matrix()
        ref = interp1d(gt[:, 0], gt[:, 1:4], axis=0)(ts)
        if not f.with_suffix(".npz").exists():
            continue
        a = np.load(f.with_suffix(".npz"))
        try:
            s, M, t, C, ok = align(a, ref, 6)
        except ValueError:
            continue
        ids = a["ids"]
        rot = Rotation.from_matrix(R[ids[ok]] @ a["E"][ok, :, :3]).mean().as_matrix()
        p = np.load(f.with_name(f.stem + "_surface.npz"))
        points = p["points"]
        target = p["reference"]
        # Apply the alternate transform to the same already voxelized sample
        x = (C[ok] - C[ok].mean(0)) @ rot.T
        y = ref[ids[ok]]
        sc = (x * (y - y.mean(0))).sum() / (x * x).sum()
        if sc <= 0:
            continue
        tr = y.mean(0) - sc * C[ok].mean(0) @ rot.T
        adjusted = sc * ((points - t) @ M / s) @ rot.T + tr
        for k, q in [("centres", points), ("attitude", adjusted)]:
            r = surface(q, target)
            rows.append(dict(run=f.stem, method=k, **r))
        np.savez_compressed(
            f.with_name(f.stem + "_attitude.npz"), points=adjusted.astype("f")
        )
    with open("out/dense/attitude.csv", "w") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
