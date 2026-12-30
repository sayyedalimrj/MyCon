"""Prior-aligned R8 guard. A visual post is not automatically a surveyed scale bar."""

from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import numpy as np, json
from pathlib import Path
from plyfile import PlyData
from scipy.spatial import cKDTree


def aggregate(points, colors, radius=0.13):
    r, g, b = colors.astype(float).T
    keep = (r > 70) & (r > 1.45 * g) & (r > 1.35 * b)
    p = points[keep]
    if not len(p):
        return []
    tree = cKDTree(p[:, :2])
    ctr = p[:: max(1, len(p) // 500), :2]
    votes = tree.query_ball_point(ctr, radius, return_length=True)
    out = []
    for k in np.argsort(-votes):
        if votes[k] < max(20, len(p) * 0.015):
            break
        q = p[tree.query_ball_point(ctr[k], radius)]
        z = np.floor(q[:, 2] / 0.15)
        med = np.array(
            [np.median(q[z == h], axis=0) for h in np.unique(z) if sum(z == h) >= 4]
        )
        if len(med) < 6 or np.ptp(med[:, 2]) < 0.8:
            continue
        xy = np.median(med[:, :2], axis=0)
        if any(np.linalg.norm(xy - r["xy"]) < 0.35 for r in out):
            continue
        mad = np.median(np.linalg.norm(med[:, :2] - xy, axis=1))
        if mad > 0.06:
            continue
        out.append(dict(xy=xy.tolist(), bands=len(med), spread_m=mad))
    return out


def estimate(records):
    fit = [a for a in records if a["role"] == "fit"]
    check = [a for a in records if a["role"] == "check"]
    if len(fit) < 2 or not check:
        raise ValueError("need two fit and one independent check")
    ids = [k for a in records for k in [a["from"], a["to"]]]
    if len(set(ids)) != len(ids) or set(a["role"] for a in records) != {"fit", "check"}:
        raise ValueError("independent endpoints required")
    if not all(
        np.isfinite(a[k]) and a[k] > 0 for a in records for k in ["measured_m", "scan"]
    ):
        raise ValueError("bad span")
    ratios = np.array([a["measured_m"] / a["scan"] for a in fit])
    keep = abs(ratios / np.median(ratios) - 1) <= 0.03
    out = {}
    for name, s in [
        ("single", ratios[0]),
        ("average", ratios.mean()),
        ("consensus", np.median(ratios[keep]) if keep.sum() > len(fit) / 2 else None),
    ]:
        if s is None:
            out[name] = {"status": "no_consensus"}
            continue
        delta = np.array([a["scan"] * s - a["measured_m"] for a in check])
        out[name] = dict(
            scale=s, mae_m=np.abs(delta).mean(), rmse_m=np.sqrt((delta**2).mean())
        )
    out["accepted_fit_indices"] = np.nonzero(keep)[0].tolist()
    return out


def run():
    root = Path("kit")
    G = json.load(open(root / "run3/registration.json"))
    H = np.array(G["reference_to_bim"])
    z = json.load(open(root / "case/solids.json"))
    design = {}
    for a in z:
        if a["material"] == "Steel" and a["size"][2] > 4 * max(a["size"][:2]):
            design.setdefault(a["id"], []).append(a["center"][:2])
    centers = np.array([np.mean(v, 0) for v in design.values()])
    rows = []
    for f, T in zip(
        sorted((root / "case").glob("*.ply")), [H @ G["part1_to_part2"], H], strict=True
    ):
        v = PlyData.read(f)["vertex"]
        p = np.stack([v[k] for k in "xyz"], 1) @ T[:3, :3].T + T[:3, 3]
        cand = aggregate(p, np.stack([v[k] for k in ["red", "green", "blue"]], 1))
        if len(cand) and len(centers):
            d = cdist([r["xy"] for r in cand], centers)
            for a, b in zip(*linear_sum_assignment(np.minimum(d, 0.20))):
                if d[a, b] < 0.20:
                    cand[a].update(guid=list(design)[b], residual_m=d[a, b])
        rows.append(dict(file=f.name, candidates=cand))
    common = set.intersection(
        *[{a["guid"] for a in s["candidates"] if "guid" in a} for s in rows]
    )
    out = Path("out/geometry")
    out.mkdir(exist_ok=True, parents=True)
    (out / "posts.json").write_text(
        json.dumps(
            dict(observations=rows, common=sorted(common), status="no surveyed scale"),
            indent=2,
        )
    )
    print(len(design), [len(r["candidates"]) for r in rows], len(common))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        print(json.dumps(estimate(json.load(open(sys.argv[1]))), indent=2))
    else:
        run()
