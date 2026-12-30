"""Controlled perturbation, never an independent accuracy estimate."""

from locate import load, rot, locate
from pathlib import Path
import json, numpy as np


def replay(folder):
    solids = json.loads((folder / "solids.json").read_text())
    steel = {
        s["id"]: s["center"][:2]
        for s in solids
        if s["material"] == "Steel" and s["size"][2] > 2 and s["size"][0] > 0.05
    }
    rooms = [
        dict(id="case", size_m=[2.90, 4.105, 3.21], steel_xy_m=list(steel.values()))
    ]
    rows = []
    for f in sorted(folder.glob("*.ply")):
        x, r = load(f)
        for angle, factor in [(37, 1.4), (-112, 0.68), (166, 2.1)]:

            def warp(p):
                return factor * p @ rot(angle).T + np.array([6, -3, 1])

            for use in (False, True):
                m = locate(warp(x), warp(r), rooms, 1 / factor, use)
                delta = warp(x) @ np.array(m["R"]).T / factor + m["translation"] - x
                rows.append(
                    dict(
                        scan=f.stem[-4:-2],
                        rotation=angle,
                        factor=factor,
                        red=use,
                        detected=m["red_candidates"],
                        matched=m["red_matches"],
                        angle_error=abs((angle + m["angle"] + 180) % 360 - 180),
                        rmse_m=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                        gap=m["gap"],
                        status=m["status"],
                    )
                )
    return rows


if __name__ == "__main__":
    import sys

    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
