"""Surface evidence with explicit missing classes, occlusion and conflict states."""

import numpy as np

from .io_tools import save, write_json


def evidence(spec, masks, labels, distance=0.10, views=2, min_gap=45):
    if views < 1 or min_gap < 1 or not np.isfinite(distance) or distance <= 0:
        raise ValueError("policy")
    if len(set(labels)) != len(labels) or "unknown" not in labels:
        raise ValueError("labels")
    if any(l["guid"] not in spec["elements"] for l in spec["links"]):
        raise ValueError("unknown element")
    detail = []
    cells = {}
    for g, e in spec["elements"].items():
        a = np.array(e["area"], float)
        dist = np.array(e["distance_m"], float)
        if (
            a.ndim != 1
            or not len(a)
            or a.shape != dist.shape
            or not np.isfinite(a + dist).all()
            or a.min() <= 0
            or dist.min() < 0
        ):
            raise ValueError("surface")
        codes = [
            labels.index(k)
            for k in spec["rules"].get(e["material"], [])
            if k in labels and k != "unknown"
        ]
        seen = np.zeros(len(a), int)
        good = seen.copy()
        bad = seen.copy()
        prev = np.full(len(a), -min_gap)
        hashes = set()
        for l in sorted(
            (l for l in spec["links"] if l["guid"] == g), key=lambda l: l["frame"]
        ):
            if l["sha256"] in hashes:
                continue
            hashes.add(l["sha256"])
            m = masks[l["image"]]
            ix = np.asarray(l["idx"])
            uv = np.asarray(l["uv"])
            if (
                m.ndim != 2
                or ix.ndim != 1
                or not len(ix)
                or ix.dtype.kind not in "iu"
                or uv.dtype.kind not in "iu"
                or uv.shape != (len(ix), 2)
                or (uv < 0).any()
                or (uv >= m.shape[::-1]).any()
                or ix.min() < 0
                or ix.max() >= len(a)
                or len(set(ix)) != len(ix)
            ):
                raise ValueError("projection")
            keep = (l["frame"] - prev[ix]) >= min_gap
            ix = ix[keep]
            x, y = uv[keep].T
            v = m[y, x]
            if v.size and (v.min() < 0 or v.max() >= len(labels)):
                raise ValueError("invalid label")
            prev[ix] = l["frame"]
            seen[ix] += 1
            hit = np.isin(v, codes)
            good[ix[hit]] += 1
            bad[ix[(~hit) & (v != labels.index("unknown"))]] += 1
        near = dist <= distance
        visible = near & (seen >= views)
        ok = visible & (good >= views) & (bad == 0)
        conflict = visible & (good > 0) & (bad > 0)
        code = np.zeros(len(a), np.uint8)
        code[visible] = 1
        code[conflict] = 2
        code[ok] = 3
        cells[g] = code
        detail.append(
            dict(
                guid=g,
                activity=e["activity"],
                material=e["material"],
                mapped=bool(codes),
                design_m2=float(a.sum()),
                near_m2=float(a[near].sum()),
                visible_m2=float(a[visible].sum()),
                supported_m2=float(a[ok].sum()),
                conflict_m2=float(a[conflict].sum()),
            )
        )
    return detail, cells


def summarize(detail, weights):
    if set(weights) != {r["activity"] for r in detail}:
        raise ValueError("schedule mismatch")
    if (
        not all(np.isfinite(w) and w >= 0 for w in weights.values())
        or sum(weights.values()) <= 0
    ):
        raise ValueError("invalid weights")
    rows = []
    for k, w in weights.items():
        subset = [r for r in detail if r["activity"] == k]
        d = {
            key: sum(r[key] for r in subset)
            for key in (
                "design_m2",
                "near_m2",
                "visible_m2",
                "supported_m2",
                "conflict_m2",
            )
        }
        mapped = sum(r["design_m2"] for r in subset if r["mapped"])
        d["weight"] = 100 * w / sum(weights.values())
        d["mapped_m2"] = mapped
        d["pct"] = (
            100 * d["supported_m2"] / d["design_m2"] if d["supported_m2"] else None
        )
        rows.append(dict(activity=k, **d))
    return dict(
        rows=rows,
        weighted=sum(r["weight"] * (r["pct"] or 0) for r in rows) / 100,
        semantic_ceiling=sum(
            r["weight"] * r["mapped_m2"] / r["design_m2"] for r in rows
        ),
    )


def export(out, spec, masks, labels, weights, **policy):
    out.mkdir(exist_ok=True, parents=True)
    detail, cells = evidence(spec, masks, labels, **policy)
    summary = summarize(detail, weights)
    save(out / "elements.csv", detail)
    save(out / "activities.csv", summary["rows"])
    write_json(out / "result.json", summary)
    np.savez_compressed(out / "states.npz", **cells)
    return summary
