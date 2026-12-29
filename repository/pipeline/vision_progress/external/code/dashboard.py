"""Standalone Persian dashboard for external scenes. No remote scripts or fonts."""

from pathlib import Path
import json, base64, csv, io
import numpy as np
from PIL import Image
from plyfile import PlyData


def img(n):
    a = Image.open(n)
    a.thumbnail((740, 418))
    buf = io.BytesIO()
    a.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def pack(xyz):
    c = (xyz.max(0) + xyz.min(0)) / 2
    return (
        np.round((xyz - c) * 1600 / np.ptp(xyz, 0).max()).astype(int).ravel().tolist(),
        c,
        1600 / np.ptp(xyz, 0).max(),
    )


def main():
    t = Path("code/template.html").read_text()
    records = list(csv.DictReader(open("results/transfer.csv", encoding="utf-8-sig")))
    scenes = []
    for directory, tag in [("fast", "ref"), ("uc", "ioc")]:
        for file in sorted(Path(directory).glob("scene*.json")):
            d = json.loads(file.read_text())
            xyz = np.load(file.with_suffix(".npy"))
            p, c, k = pack(xyz)
            geo = {v["guid"]: v for v in d["rows"]}
            rows = [
                r for r in records if r["scene"] == file.stem and r["dataset"] == tag
            ]
            points = []
            for r in rows:
                a = geo[r["guid"]]
                points.append(
                    [
                        *np.rint((np.mean(a["bounds"], 0) - c) * k)
                        .astype(int)
                        .tolist(),
                        *[
                            int(r[key]) if r[key] else -1
                            for key in [
                                "truth",
                                "initial",
                                "frozen",
                                "size_gate",
                                "forward",
                                "leave_out",
                            ]
                        ],
                        r["guid"],
                        r["category"],
                    ]
                )
            scenes.append(
                dict(
                    points=p,
                    objects=points,
                    group=rows[0]["split"],
                    id=int(file.stem[-3:]),
                    n=d["points"],
                    method=d["source"].split("/")[-1],
                )
            )
    ply = PlyData.read("video_out/pair.ply")["vertex"]
    xyz = np.stack([ply[k] for k in "xyz"], axis=1)
    sample = np.random.default_rng(12).choice(len(xyz), 24000, replace=False)
    pts, _, _ = pack(xyz[sample])
    rgb = np.stack([ply[k] for k in ["red", "green", "blue"]], axis=1)[sample]
    scenes.append(
        dict(
            points=pts,
            colors=["#%02x%02x%02x" % tuple(v) for v in rgb],
            objects=[],
            group="movie",
            id=0,
            n=len(ply),
            method="D5.2 | SGBM | 47s + 132s",
        )
    )
    t = t.replace(
        "DATA_HERE", json.dumps(scenes, separators=(",", ":")).replace("<", "\\u003c")
    )
    for f in ["094.jpg", "264.jpg"]:
        t = t.replace("FRAME" + f, img("frames/" + f)).replace(
            "MASK" + f, img("video_out/overlay_" + f)
        )
    Path("MyCON_External_R3.html").write_text(t)


if __name__ == "__main__":
    main()
