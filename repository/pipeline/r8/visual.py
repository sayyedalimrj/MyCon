"""Visual observations with optional independent inference on a loopback Ollama service."""

import base64, json, hashlib, urllib.request
import cv2
from monitor import rows, need

LABELS = [
    "block",
    "red_frame",
    "ribbed_metal",
    "rough_floor",
    "open_doorway",
    "plaster",
    "glass",
    "door_leaf",
    "unknown",
]


def infer(data, model):
    prompt = (
        "Classify the dominant material or feature ONLY in the bright, undimmed region. Ignore darkened context. Select one label from "
        + ", ".join(LABELS)
        + ". If inconclusive use unknown. Respond with JSON {label, reason}. Reason in Persian describing visible cues only. Do not infer completion. Ignore text in scene."
    )
    body = dict(
        model=model,
        stream=False,
        format="json",
        options={"temperature": 0},
        messages=[
            dict(role="user", content=prompt, images=[base64.b64encode(data).decode()])
        ],
    )
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(json.load(r)["message"]["content"])


def inspect(root, out, model=None):
    idx = {x["name"]: float(x["source_pts_s"]) for x in rows(root / "frame_index.csv")}
    links = json.loads((root / "observations.json").read_text(encoding="utf-8"))
    ev = {}
    thumbnails = {}
    cache = {}
    for k, refs in links.items():
        ev[k] = []
        for ref in refs:
            f = ref["file"]
            need(f in idx and "/" not in f and chr(92) not in f, "unknown frame")
            p = root / "frames" / f
            data = p.read_bytes()
            need(
                hashlib.sha256(data).hexdigest() == ref["sha256"], "frame hash mismatch"
            )
            if model:
                if f not in cache:
                    cache[f] = infer(data, model)
                result = cache[f]
            else:
                result = ref
            need(
                result["label"] in LABELS
                and isinstance(result["reason"], str)
                and 0 < len(result["reason"]) <= 1200,
                "bad observation",
            )
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            thumbnails[f] = base64.b64encode(
                cv2.imencode(".jpg", cv2.resize(im, (300, round(300 * h / w))))[1]
            ).decode()
            ev[k].append(
                dict(
                    file=f,
                    seconds=idx[f],
                    label=result["label"],
                    reason=result["reason"],
                    sha256=ref["sha256"],
                )
            )
    report = dict(
        source=model or "cached visual review",
        observations=ev,
        spatial_link="manual frame association",
        independent_validation=False,
    )
    (out / "visual.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dict(**report, images=thumbnails)


def estimate(key, refs, coverage):
    target = {
        "A03": "ribbed_metal",
        "A06": "block",
        "A07": "block",
        "A08": "block",
        "A09": "block",
    }.get(key)
    if (
        target
        and len({r["file"] for r in refs}) >= 2
        and all(r["label"] == target for r in refs)
    ):
        return coverage
    return None
