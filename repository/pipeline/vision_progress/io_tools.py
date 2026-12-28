"""Portable inputs. No fixed site geometry, activity IDs or camera orientations."""

import csv, json, hashlib
import numpy as np
from pathlib import Path
import cv2


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def write_json(path, d):
    path.write_text(
        json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def frames(video, out, interval=2):
    if interval <= 0:
        raise ValueError("step must be positive")
    c = cv2.VideoCapture(str(video))
    if not c.isOpened():
        raise ValueError("Cannot decode video")
    fps = c.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS needed")
    block = max(1, round(interval * fps))
    best = None
    rows = []
    i = 0
    while True:
        ok, im = c.read()
        if ok and i % max(1, block // 8) == 0:
            h, w = im.shape[:2]
            ratio = min(1.0, 960 / max(h, w))
            im = cv2.resize(im, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            score = cv2.Laplacian(gray, cv2.CV_32F).var() * (
                0.1 + np.mean((gray > 12) & (gray < 245))
            )
            if best is None or score > best[0]:
                best = (score, i, im)
        if not ok or (i + 1) % block == 0:
            if best is not None:
                name = f"frame_{best[1]:010d}.jpg"
                if not cv2.imwrite(str(out / name), best[2]):
                    raise IOError(name)
                rows.append(
                    dict(file=name, frame=best[1], seconds=round(best[1] / fps, 3))
                )
                best = None
        if not ok:
            break
        i += 1
    c.release()
    if not rows:
        raise ValueError("No frames")
    return rows


def project(video, manifest, out, step=2, include_uv=False):
    """Each camera projects BIM XYZ directly into the decoded, undistorted video."""
    config = json.loads(manifest.read_text(encoding="utf-8"))
    c = cv2.VideoCapture(str(video))
    if not c.isOpened():
        raise ValueError("Unreadable video")
    records = []
    elements = config["elements"]
    meta = {}
    all_pts = []
    i = 0
    for el in elements:
        gid = el["guid"]
        if gid in meta:
            raise ValueError("duplicate GUID")
        pts = np.array(el["samples"], float)
        if (
            pts.ndim != 2
            or pts.shape[1] != 3
            or not len(pts)
            or not np.isfinite(pts).all()
        ):
            raise ValueError("samples")
        area = el["area"]
        if len(area) != len(pts) or not np.all(np.isfinite(area)) or min(area) <= 0:
            raise ValueError("invalid sample areas")
        meta[gid] = dict(
            activity=el["activity"],
            material=el["material"],
            weight=el["weight"],
            area=area,
        )
        all_pts.append(pts)
    cloud = np.vstack(all_pts)
    cameras = {int(cam["frame"]): cam for cam in config["cameras"]}
    if len(cameras) != len(config["cameras"]):
        raise ValueError("duplicate cameras")
    while cameras and c.grab():
        index = i
        i += 1
        if index not in cameras:
            continue
        cam = cameras.pop(index)
        ok, im = c.retrieve()
        if not ok:
            raise ValueError("camera frame missing")
        h, w = im.shape[:2]
        if [w, h] != cam["size"]:
            raise ValueError("calibration resolution mismatch")
        P = np.array(cam["P"], float)
        if P.shape != (3, 4) or not np.isfinite(P).all():
            raise ValueError("invalid projection")
        q = cloud @ P[:, :3].T + P[:, 3]
        z = q[:, 2]
        xy = q[:, :2] / np.maximum(z[:, None], 1e-8)
        inside = (
            (z > 0.05)
            & (xy[:, 0] >= 0)
            & (xy[:, 1] >= 0)
            & (xy[:, 0] < w)
            & (xy[:, 1] < h)
        )
        a = xy[inside].astype(int)
        depth = np.full((h, w), np.inf, np.float32)
        np.minimum.at(depth, (a[:, 1], a[:, 0]), z[inside])
        local = cv2.erode(depth, np.ones((7, 7), np.uint8))
        seen = inside.copy()
        seen[inside] = z[inside] - local[a[:, 1], a[:, 0]] <= float(
            config.get("depth_m", 0.08)
        )
        start = 0
        for j, el in enumerate(elements):
            end = start + len(el["samples"])
            idx = np.flatnonzero(seen[start:end])
            uv = xy[start + idx].astype(np.int32)
            start = end
            if len(idx) < 8:
                continue
            mask = np.zeros((h, w), np.uint8)
            mask[uv[:, 1], uv[:, 0]] = 255
            mask = cv2.dilate(
                mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
            )
            x, y, b, d = cv2.boundingRect(mask)
            if min(b, d) < 24:
                continue
            crop = im.copy()
            crop[mask == 0] //= 5
            name = f"t{index:09d}_{j:06d}.jpg"
            if not cv2.imwrite(str(out / name), crop[y : y + d, x : x + b]):
                raise IOError(name)
            records.append(
                dict(file=name, frame=index, guid=el["guid"], idx=idx.tolist())
            )
            if include_uv:
                records[-1]["uv"] = uv.tolist()
    c.release()
    if cameras:
        raise ValueError("Calibrated frames missing from input")
    return meta, records


def from_r8(case, run):
    """Adapter only. Pull indices and surface areas, never review files."""
    mapping = read(case / "mapping.csv")
    boxes = json.loads((case / "solids.json").read_text())
    meta = {}
    lookup = {}
    for el in mapping:
        key = el["activity_id"]
        gid = el["ifc_global_id"]
        bb = [b for b in boxes if b["id"] == gid]
        areas = []
        for b in bb:
            s = np.array(b["size"])
            axis = (s[:2] if b["material"] in ("Block", "Plaster") else s).argmin()
            a = np.delete(s, axis)
            n = int(np.prod(np.ceil(a / 0.05)))
            areas.extend([float(np.prod(a) / n)] * n)
        meta[gid] = dict(
            activity=key,
            material=bb[0]["material"],
            weight=float(el["weight"]),
            area=areas,
        )
        lookup.setdefault(key, []).extend((gid, j) for j in range(len(areas)))
    records = []
    for obs in json.loads((run / "links.json").read_text()):
        f = obs["file"]
        if (
            Path(f).name != f
            or hashlib.sha256((run / "crops" / f).read_bytes()).hexdigest()
            != obs["sha256"]
        ):
            raise ValueError("changed crop")
        by = {}
        for ix in obs["indices"]:
            gid, j = lookup[obs["key"]][ix]
            by.setdefault(gid, []).append(j)
        if set(by) != set(obs["guids"]):
            raise ValueError("sample mapping mismatch")
        for gid, idx in by.items():
            records.append(
                dict(file=f, frame=int(Path(obs["frame"]).stem[1:]), guid=gid, idx=idx)
            )
    return meta, records
