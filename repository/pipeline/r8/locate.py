"""Use verified pinhole intrinsics and part-specific poses for spatial evidence."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import json, hashlib, cv2
from monitor import rows, face, need
from plyfile import PlyData


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def cameras(root):
    import pycolmap as pc

    for name, h in json.loads((root / "reference.json").read_text()).items():
        need(
            Path(name).name == name and sha(root / "sparse" / name) == h,
            "Camera checkpoint mismatch",
        )
    rec = pc.Reconstruction(str(root / "sparse"))
    reg = json.loads((root / "registration.json").read_text())
    T = np.eye(4)
    T[:3, :3] = np.array(reg["M"]).T
    T[:3, 3] = reg["T"]
    rep = json.loads((root / "Report.json").read_text())
    group = {n: j for j, g in enumerate(rep["groups"]) for n in g["parts"]}
    need(len(rep["groups"]) == 2, "Expected two R8 groups")
    by = {}
    for tile in rep["tiles"]:
        for r in tile["depth_checks"]:
            by.setdefault(r["name"], set()).add(group[tile["index"]])
    poses = {}
    for im in rec.images.values():
        group_ids = by.get(im.name, set())
        if len(group_ids) != 1:
            continue
        cam = im.camera
        need(cam.model.name == "PINHOLE", "rectified images only")
        poses[Path(im.name).name] = dict(
            K=cam.calibration_matrix().tolist(),
            E=im.cam_from_world().matrix().tolist(),
            size=[cam.width, cam.height],
            part=next(iter(group_ids)),
        )
    return dict(
        poses=poses,
        transform=T.tolist(),
        registered=rec.num_reg_images(),
        reprojection_px=rec.compute_mean_reprojection_error(),
    )


def projection(P, X):
    q = X @ P[:, :3].T + P[:, 3]
    return q[:, :2] / np.maximum(q[:, 2:], 1e-8), q[:, 2]


def sample(root, out):
    boxes = json.loads((root / "solids.json").read_text())
    v = PlyData.read(str(out / "Room13_R8_Clean_m.ply"))["vertex"]
    p = np.stack([v[k] for k in "xyz"], 1)
    tree = cKDTree(p)
    groups = {}
    for link in rows(root / "mapping.csv"):
        a = link["activity_id"]
        g = groups.setdefault(a, [])
        for b in boxes:
            if b["id"] != link["ifc_global_id"]:
                continue
            pts, w = face(b)
            g.extend((q, w, b["id"]) for q in pts)
    return p, {
        k: (
            np.array([i[0] for i in v]),
            np.array([i[1] for i in v]),
            np.array([i[2] for i in v]),
            tree.query(np.array([i[0] for i in v]))[0] <= 0.10,
        )
        for k, v in groups.items()
    }


def locate(root, out):
    bundle = json.loads((root / "poses.json").read_text())
    H = np.load(out / "H.npy")
    M = np.load(out / "M.npy")
    p, groups = sample(root, out)
    all_views = {k: [] for k in groups}
    for f in sorted((root / "rectified").glob("*.jpg")):
        if f.name not in bundle["poses"]:
            continue
        b = bundle["poses"][f.name]
        mat = H @ (M if b["part"] == 0 else np.eye(4)) @ np.array(bundle["transform"])
        ext = np.array(b["E"])
        centre = (mat @ np.r_[-ext[:, :3].T @ ext[:, 3], 1])[:3]
        P = np.array(b["K"]) @ np.array(b["E"]) @ np.linalg.inv(mat)
        w, h = b["size"]
        rgb = cv2.imread(str(f))
        need(rgb is not None and rgb.shape[:2] == (h, w), "wrong image dimensions")
        depth = np.full((h, w), np.inf, np.float32)
        uv, z = projection(P, p)
        ok = (
            (z > 0.2)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
        x, y = uv[ok].astype(int).T
        np.minimum.at(depth, (y, x), z[ok])
        depth = cv2.erode(depth, np.ones((7, 7), np.uint8))
        for k, (pts, area, ids, near) in groups.items():
            # A camera behind an interior wall cannot inspect that face.
            if k in ("A06", "A07", "A08", "A09", "A10") and not (
                0 < centre[0] < 2.9 and 0 < centre[1] < 4.105
            ):
                continue
            uv, z = projection(P, pts)
            ix = np.where(
                near
                & (z > 0.35)
                & (uv[:, 0] >= 4)
                & (uv[:, 0] < w - 4)
                & (uv[:, 1] >= 4)
                & (uv[:, 1] < h - 4)
            )[0]
            xy = uv[ix].astype(int)
            d = depth[xy[:, 1], xy[:, 0]]
            ix = ix[np.abs(d - z[ix]) * np.linalg.norm(mat[:3, 0]) <= 0.13]
            if len(ix) < 12:
                continue
            xy = uv[ix].astype(np.int32)
            if np.prod(np.ptp(xy, axis=0)) < 4000:
                continue
            all_views[k].append((f.name, ix, xy))
    crops = out / "crops"
    crops.mkdir(exist_ok=True)
    records = []
    for k, views in all_views.items():
        pts, weight, ids, near = groups[k]
        hits = np.zeros(len(pts), int)
        chosen = []
        for j in range(5):
            if not views:
                break
            n = max(
                range(len(views)),
                key=lambda i: (
                    weight[views[i][1]] / (1 + hits[views[i][1]]) ** 2
                ).sum(),
            )
            name, ix, xy = views.pop(n)
            if any(abs(int(name[1:-4]) - int(a[1:-4])) < 45 for a in chosen):
                continue
            chosen.append(name)
            hits[ix] += 1
            img = cv2.imread(str(root / "rectified" / name))
            mask = np.zeros(img.shape[:2], np.uint8)
            mask[xy[:, 1], xy[:, 0]] = 255
            mask = cv2.dilate(
                mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            )
            img[mask == 0] //= 5
            x, y, w, h = cv2.boundingRect(mask)
            crop = img[y : y + h, x : x + w]
            fn = k + "_" + name
            cv2.imwrite(str(crops / fn), crop)
            records.append(
                dict(
                    key=k,
                    frame=name,
                    file=fn,
                    sha256=sha(crops / fn),
                    source_hash=sha(root / "rectified" / name),
                    guids=np.unique(ids[ix]).tolist(),
                    indices=ix.tolist(),
                )
            )
    (out / "links.json").write_text(json.dumps(records))
    return records, groups


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if (root / "sparse").exists():
        (root / "poses.json").write_text(json.dumps(cameras(root)))
    print(len(locate(root, out)[0]))


def assess(root, out, model=None):
    from visual import infer, LABELS
    import base64

    records, groups = locate(root, out)
    cache = (
        {}
        if model
        else json.loads((root / "crop_reviews.json").read_text(encoding="utf8"))
    )
    ev = {k: [] for k in groups}
    images = {}
    summary = {}
    by_id = {}
    for k, (pts, area, ids, near) in groups.items():
        expected = {
            "A03": "ribbed_metal",
            "A06": "block",
            "A07": "block",
            "A08": "block",
            "A09": "block",
        }.get(k)
        hits = np.zeros(len(pts), int)
        visible = hits.copy()
        conflict = hits.copy()
        for r in records:
            if r["key"] != k:
                continue
            f = r["file"]
            data = (out / "crops" / f).read_bytes()
            if model:
                res = infer(data, model)
            else:
                res = cache.get(f, {})
                if (
                    res.get("sha256") != r["sha256"]
                    or res.get("source_hash") != r["source_hash"]
                ):
                    res = dict(
                        label="unknown", reason="تصویر تغییر کرده یا ارزیابی نشده است."
                    )
            label = res["label"]
            reason = res["reason"]
            need(
                label in LABELS and isinstance(reason, str) and 0 < len(reason) <= 1200,
                "bad response",
            )
            ix = r["indices"]
            visible[ix] += 1
            if label == expected:
                hits[ix] += 1
            elif label != "unknown":
                conflict[ix] += 1
            images[f] = base64.b64encode(data).decode()
            ev[k].append(
                dict(
                    file=f,
                    frame=int(r["frame"][1:-4]),
                    label=label,
                    reason=reason,
                    guids=r["guids"],
                    cells=len(ix),
                )
            )
        good = near & (hits >= 2) & (conflict == 0)

        def result(mask):
            def pct(x):
                return round(
                    float(100 * np.sum(area[x & mask]) / np.sum(area[mask])), 2
                )

            return dict(
                two_view_pct=pct(visible >= 2),
                supported_pct=pct(good) if good[mask].any() else None,
                conflicting_pct=pct(conflict > 0) if expected else None,
            )

        summary[k] = result(np.ones(len(area), bool))
        for guid in np.unique(ids):
            by_id[str(guid)] = result(ids == guid)
    report = dict(
        source=model or "crop review",
        observations=ev,
        spatial_link="calibrated projection",
        independent_validation=False,
        summary=summary,
        elements=by_id,
    )
    (out / "visual.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dict(**report, images=images)
