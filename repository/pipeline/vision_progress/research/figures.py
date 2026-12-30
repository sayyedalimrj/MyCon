"""Reproduce the manuscript's plots from the saved evidence, no network."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, cv2, json
from plyfile import PlyData
from scipy.spatial import cKDTree
from change import read_video

O = Path("out/figures")
O.mkdir(exist_ok=True, parents=True)
navy = "#18364d"
green = "#008579"
red = "#bb5031"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "text.color": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#c6d6db",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
    }
)


def save(n):
    plt.savefig(O / (n + ".png"), dpi=184, bbox_inches="tight", pad_inches=0.05)
    plt.close()


def frames():
    seq = [read_video(f"out/time/T{j}.mp4")[0] for j in range(5)]
    fig, ax = plt.subplots(
        2, 4, figsize=(9, 7), gridspec_kw=dict(hspace=0.04, wspace=0.04)
    )
    for k, (i, j) in enumerate([(35, 1), (15, 2), (21, 3), (43, 4)]):
        for row, t in enumerate([0, j]):
            a = ax[row, k]
            a.axis("off")
            a.imshow(seq[t][i][:, :, ::-1])
            a.text(
                0.04,
                0.91,
                f"T{t}   /   f{i}",
                transform=a.transAxes,
                color="white",
                bbox=dict(facecolor=navy, alpha=0.88, edgecolor="none"),
            )
    save("stages")
    order = json.load(open("out/clip/replay.json"))["order"]
    col = np.array(
        [
            [45, 102, 147],
            [229, 173, 110],
            [121, 183, 203],
            [92, 138, 121],
            [208, 65, 58],
            [112, 66, 114],
            [206, 210, 212],
        ],
        "uint8",
    )
    fig, ax = plt.subplots(1, 4, figsize=(9, 3.8), gridspec_kw=dict(wspace=0.03))
    for k, i in enumerate([5, 21]):
        m = cv2.imread("out/clip/" + order[i] + ".png", 0)
        for a, img in zip(ax[2 * k : 2 * k + 2], [seq[0][i][:, :, ::-1], col[m]]):
            a.imshow(img)
            a.axis("off")
    save("semantic")


def surfaces():
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.5), gridspec_kw=dict(wspace=0.06))
    stem = "out/dense/plant_40_"
    a = np.load(stem + "da3_surface.npz")
    gt = a["reference"]
    for t, z, x in zip(
        ["RGB-D reference", "DA3-Small", "COLMAP + MVS"],
        [gt, a["points"], np.load(stem + "sfm_surface.npz")["points"]],
        ax,
    ):
        x.set_title(t)
        x.set_aspect("equal")
        x.set_facecolor("#102c3c")
        x.scatter(*gt[:, :2].T, s=0.24, c="#58707e")
        c = np.where(cKDTree(gt).query(z)[0] > 0.05, "#fa865d", "#77e4c4")
        x.scatter(z[:, 0], z[:, 1], s=0.36, c=c)
        m = np.median(gt[:, :2], axis=0)
        x.set_xlim(m[0] - 2.4, m[0] + 2.4)
        x.set_ylim(m[1] - 2.4, m[1] + 2.4)
        x.set_xticks([])
        x.set_yticks([])
    save("surface")


def changes():
    x = pd.read_csv("out/progress/changes.csv")
    x = x[~x.series.str.startswith("ref")]
    f, ax = plt.subplots(
        1, 3, figsize=(10, 3), width_ratios=[6, 4, 2], sharey=True, layout="constrained"
    )
    for (k, g), title, a in zip(
        x.groupby("series"), ["Building section", "Demonstrator", "Steel hall"], ax
    ):
        a.set_title(title)
        a.set_ylim(-48, 65)
        a.axhline(0, color=navy, lw=0.6)
        a.grid(axis="y", color="#d8e3e5")
        a.set_axisbelow(True)
        z = np.arange(len(g))
        for d, v, c, n in [
            (-0.18, "true_delta", green, "Reference"),
            (0.18, "estimated_delta", red, "Estimate"),
        ]:
            a.bar(z + d, 100 * g[v] / g.n, 0.36, color=c, label=n)
        a.set_xticks(z, [f"{a}–{b}" for a, b in zip(g.start, g.end)], fontsize=9)
    ax[0].set_ylabel("Change (percentage points)")
    ax[0].legend(frameon=False, loc="lower left", ncol=2)
    save("changes")


def room():
    f, ax = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    v = PlyData.read("out/geometry/R8_local.ply")["vertex"][::5]
    c = np.stack([v[k] for k in ["red", "green", "blue"]], axis=1) / 255.0
    x, y, z = [v[a] for a in "xyz"]
    for a, (u, w), title in zip(
        ax,
        [(x, y), (0.85 * x - 0.53 * y, z - 0.21 * x - 0.34 * y)],
        ["Plan   /   m", "Oblique view"],
    ):
        a.set_facecolor("#142e3c")
        a.set_aspect("equal")
        a.set_title(title)
        a.scatter(u, w, s=0.023, c=c, alpha=0.65)
        a.set_xlim(np.percentile(u, 0.5) - 0.1, np.percentile(u, 99.5) + 0.1)
        a.set_ylim(np.percentile(w, 0.5) - 0.1, np.percentile(w, 99.5) + 0.1)
        if title.startswith("Oblique"):
            a.set_xticks([])
            a.set_yticks([])
    save("cloud")


if __name__ == "__main__":
    frames()
    changes()
    surfaces()
    room()
