"""Uniform diagnostic across the complete edited movie, distinct from the calibrated pair."""

from pathlib import Path
import sys
import cv2 as cv, numpy as np, onnxruntime as ort
from scan import table
from vision_progress.pixel import dense
from vision_progress.context import sample
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax
import json


def main(weights, video):
    cv.setNumThreads(2)
    ort.disable_telemetry_events()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    net = ort.InferenceSession(weights, opt, providers=["CPUExecutionProvider"])
    ann = json.loads(Path("code/regions.json").read_text())
    labels = ["concrete", "metal", "wood", "other", "unknown"]
    examples = []
    for name in ann:
        im = cv.imread(str(Path("frames") / name))
        examples.append(sample(dense(net, im), im, ann[name], labels[:-1], [1280, 720]))
    x, y = [np.concatenate(col) for col in zip(*examples)]
    clf = LogisticRegression(C=2, class_weight="balanced", max_iter=400).fit(x, y)
    cap = cv.VideoCapture(video, cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 3])
    if not cap.isOpened():
        raise ValueError("video decode")
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv.CAP_PROP_FPS)
    rows = []
    gallery = []
    for i in range(0, n, round(3 * fps)):
        cap.set(cv.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if not ok:
            raise ValueError(i)
        im = cv.resize(im, (640, 360), interpolation=cv.INTER_AREA)
        z = dense(net, im)
        s = softmax(
            cv.resize((z @ clf.coef_.T + clf.intercept_).astype("f"), (640, 360)),
            axis=-1,
        )
        mask = s.argmax(2).astype("uint8")
        mask[s.max(2) < 0.55] = 4
        rows.append(
            dict(
                second=i / fps,
                frame=i,
                **{k: float((mask == j).mean()) for j, k in enumerate(labels)},
            )
        )
        tile = cv.resize(im, (224, 126))
        cv.putText(
            tile,
            f"{i / fps:.0f}s",
            (6, 119),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 255),
            1,
            cv.LINE_AA,
        )
        gallery.append(tile)
        print(i, flush=True)
    cap.release()
    table("video_out/timeline.csv", rows)
    while len(gallery) % 6:
        gallery.append(np.zeros_like(tile))
    cv.imwrite(
        "video_out/timeline.jpg",
        np.vstack([np.hstack(gallery[i : i + 6]) for i in range(0, len(gallery), 6)]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
