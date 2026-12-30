"""Controlled visual intervention and separate image-only change reader.
The renderer writes a hidden key. The reader never gets stage, colour parameters or masks.
Both have camera calibration and planned surfaces. Verify only after freezing output."""

import cv2 as cv, numpy as np, json, shutil, csv, subprocess, hashlib
from pathlib import Path

cv.setNumThreads(1)


def surfaces(solids):
    out = []
    for obj in solids:
        mat = obj["material"]
        if mat not in ("Screed", "Plaster"):
            continue
        c = np.array(obj["center"])
        d = np.array(obj["size"])
        a = int(np.argmin(d))
        b, j = [k for k in range(3) if k != a]
        out.append(
            [
                mat,
                obj["id"],
                a,
                c[a],
                c[b] - d[b] / 2,
                c[b] + d[b] / 2,
                c[j] - d[j] / 2,
                c[j] + d[j] / 2,
            ]
        )
    for g in sorted(set(r["id"] for r in solids if r["material"] == "Glass")):
        parts = [r for r in solids if r["id"] == g]
        edges = np.array(
            [
                np.array(r["center"]) + s * np.array(r["size"]) / 2
                for r in parts
                for s in (-1, 1)
            ]
        )
        lo = edges.min(0)
        hi = edges.max(0)
        a = int(np.argmin(hi - lo))
        b, j = [k for k in range(3) if k != a]
        out.append(["Glass", g, a, (hi[a] + lo[a]) / 2, lo[b], hi[b], lo[j], hi[j]])
    return out


def cast(P, planes, width, height):
    A = np.linalg.inv(P[:, :3])
    C = -A @ P[:, 3]
    v, u = np.indices((height, width), dtype="f")
    rays = A.astype("f") @ np.stack(
        [u.ravel(), v.ravel(), np.ones(width * height, "f")]
    )
    z = np.full(width * height, np.inf)
    index = np.full(len(z), -1, "i")
    U = np.zeros(len(z), "f")
    V = U.copy()
    for i, (_, g, a, pos, x, y, l, h) in enumerate(planes):
        b, j = [k for k in range(3) if k != a]
        f = (pos - C[a]) / np.where(abs(rays[a]) < 1e-8, 1e-8, rays[a])
        s = C[b] + rays[b] * f
        t = C[j] + rays[j] * f
        ok = (f > 0.05) & (f < z) & (s >= x) & (s <= y) & (t >= l) & (t <= h)
        index[ok] = i
        z[ok] = f[ok]
        U[ok] = s[ok]
        V[ok] = t[ok]
    return index, U, V


def read_video(f):
    v = cv.VideoCapture(str(f))
    frames = []
    while True:
        ok, im = v.read()
        if not ok:
            break
        frames.append(im)
    fps = v.get(cv.CAP_PROP_FPS)
    v.release()
    if not frames:
        raise ValueError(f)
    return frames, fps


def render(source, cam, planes, output):
    ims, fps = read_video(source)
    height, width = ims[0].shape[:2]
    output.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, output / "T0.mp4")
    # First plane lower half, then all plaster; window and screed are cumulative.
    first = next(i for i, s in enumerate(planes) if s[0] == "Plaster")
    area = lambda p: (p[5] - p[4]) * (p[7] - p[6])
    design = {
        m: sum(area(s) if m != "Glass" else 1 for s in planes if s[0] == m)
        for m in ["Plaster", "Screed", "Glass"]
    }
    truth = {
        str(t): dict(
            Plaster=0
            if not t
            else area(planes[first]) / 2
            if t == 1
            else design["Plaster"],
            Glass=design["Glass"] if t >= 3 else 0,
            Screed=design["Screed"] if t >= 4 else 0,
        )
        for t in range(5)
    }
    (output / "key.json").write_text(
        json.dumps(dict(design=design, stages=truth, simulated=True), indent=2)
    )
    writers = [
        subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv444p",
                str(output / f"T{t}.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        for t in range(1, 5)
    ]
    for n, im in enumerate(ims):
        if n not in cam:
            for w in writers:
                w.stdin.write(im.tobytes())
            continue
        idx, U, V = cast(cam[n], planes, width, height)
        shade = (
            cv.GaussianBlur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), (0, 0), 12)
            .ravel()
            .astype(float)
        )
        base = im.reshape(-1, 3).astype(float)
        new = base.copy()
        for stage, w in enumerate(writers, 1):
            for j, (mat, g, a, p, x, y, l, h) in enumerate(planes):
                mask = idx == j
                if stage == 1:
                    if j != first:
                        continue
                    mask &= V < (l + h) / 2
                elif (stage, mat) not in [(2, "Plaster"), (3, "Glass"), (4, "Screed")]:
                    continue
                u, v = U[mask], V[mask]
                light = shade[mask]
                if mat == "Plaster":
                    colour = (
                        165 + 0.23 * light + 1.6 * np.sin(u * 290) * np.sin(v * 242)
                    )[:, None] + [-8, 1, 6]
                if mat == "Screed":
                    tile = (np.mod(u - x, 0.6) < 0.007) | (np.mod(v - l, 0.6) < 0.007)
                    colour = (
                        118
                        + light * 0.32
                        + 8 * np.sin(8 * u + 2 * np.sin(3 * v))
                        - 64 * tile
                    )[:, None] + [-13, 0, 9]
                if mat == "Glass":
                    frame = (
                        np.minimum.reduce(
                            [u - x, y - u, v - l, h - v, abs(u - (x + y) / 2)]
                        )
                        < 0.05
                    )
                    colour = 0.45 * base[mask] + [104, 70, 37]
                    colour[frame] = [49, 52, 55]
                new[mask] = colour
            w.stdin.write(np.clip(new, 0, 255).astype("uint8").tobytes())
    for w in writers:
        w.stdin.close()
        assert w.wait() == 0


def detect(source, query, cam, planes, policy=2):
    # Independent frame differencing at 3 cm surface cells. Count each cell only once.
    a, _ = read_video(source)
    b, _ = read_video(query)
    assert len(a) == len(b)
    h, w = a[0].shape[:2]
    pools = {}
    for n, P in cam.items():
        ix, u, v = cast(P, planes, w, h)
        delta = cv.blur(cv.absdiff(a[n], b[n]).max(2).astype("f"), (5, 5)).ravel()
        for k, plane in enumerate(planes):
            mat, g, axis, pos, x, y, l, t = plane
            nx, nv = int(np.ceil((y - x) / 0.03)), int(np.ceil((t - l) / 0.03))
            keep = ix == k
            N = nx * nv
            cell = np.clip(
                ((u[keep] - x) * nx / (y - x)).astype(int), 0, nx - 1
            ) * nv + np.clip(((v[keep] - l) * nv / (t - l)).astype(int), 0, nv - 1)
            den = np.bincount(cell, minlength=N)
            fr = np.bincount(cell, weights=delta[keep] > 23, minlength=N) / np.maximum(
                den, 1
            )
            if k not in pools:
                pools[k] = np.zeros((3, N), "i")
            pools[k] += np.stack(
                [den >= 3, (den >= 3) & (fr >= 0.6), (den >= 3) & (fr <= 0.2)]
            ).astype("i")
    result = {}
    for k, (views, yes, no) in pools.items():
        mat, g, axis, pos, x, y, l, t = planes[k]
        N = len(views)
        area = (y - x) * (t - l)
        seen = views >= policy
        hit = (yes >= policy) & (yes >= views * 0.6) & (no == 0)
        neg = (no >= policy) & (no >= views * 0.6) & (yes == 0)
        r = result.setdefault(
            g, dict(kind=mat, area=0.0, visible=0.0, supported=0.0, unresolved=0.0)
        )
        for key, val in [
            ("area", 1),
            ("visible", seen.mean()),
            ("supported", hit.mean()),
            ("unresolved", 1 - (hit | neg).mean()),
        ]:
            r[key] += val * area
    for r in result.values():
        r["quantity"] = (
            r["supported"]
            if r["kind"] != "Glass"
            else (
                int(r["supported"] >= 0.8 * r["visible"])
                if r["visible"] >= 0.15 * r["area"]
                else None
            )
        )
    return result


def run():
    src = Path("vlm/example/demo.mp4")
    out = Path("out/time")
    cam = {
        r["frame"]: np.array(r["P"])
        for r in json.load(open("vlm/example/cameras.json"))["cameras"]
    }
    pl = surfaces(json.load(open("kit/case/solids.json")))
    render(src, cam, pl, out)
    tests = sorted(
        out.glob("T*.mp4"), key=lambda f: hashlib.sha256(f.read_bytes()).digest()
    )
    frozen = {}
    for f in tests:
        frozen[hashlib.sha256(f.read_bytes()).hexdigest()] = detect(src, f, cam, pl)
    (out / "frozen.json").write_text(json.dumps(frozen))
    key = json.load(open(out / "key.json"))
    rows = []
    for f in sorted(tests):
        z = frozen[hashlib.sha256(f.read_bytes()).hexdigest()]
        (out / (f.stem + ".json")).write_text(json.dumps(z))
        for m in key["design"]:
            target = key["stages"][f.stem[1:]][m]
            parts = [r for r in z.values() if r["kind"] == m]
            pred = (
                sum(r["quantity"] for r in parts)
                if all(r["quantity"] is not None for r in parts)
                else None
            )
            rows.append(
                dict(
                    stage=f.stem,
                    kind=m,
                    design=key["design"][m],
                    actual_sim=target,
                    supported=pred,
                    visible_m2=sum(r["visible"] for r in parts),
                    unresolved_m2=sum(r["unresolved"] for r in parts),
                    error=None if pred is None else pred - target,
                )
            )
    with (out / "score.csv").open("w") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run()
