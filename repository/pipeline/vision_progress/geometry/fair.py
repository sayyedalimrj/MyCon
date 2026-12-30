"""One serial CPU replay per engine. Warm-up excluded. Same resized RGB pixels."""

from reconstruct import windows, da3, sfm
from pathlib import Path
import time, tempfile, json
import resource, cv2, sys


def main(method):
    out = Path("matched")
    out.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    if method == "da3":
        import torch

        torch.set_num_threads(4)
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained("da3").to("cpu").eval()
    with tempfile.TemporaryDirectory() as tmp:
        for name in ["desk", "room"]:
            for start, files in windows(Path(name), [0, 240, 480]):
                images = []
                for f in files:
                    dest = Path(tmp) / f.name
                    cv2.imwrite(
                        str(dest),
                        cv2.resize(
                            cv2.imread(str(f)), (504, 378), interpolation=cv2.INTER_AREA
                        ),
                    )
                    images.append(dest)

                def run():
                    return sfm(images) if method == "sfm" else da3(model, images, 504)

                if start == 0 and name == "desk":
                    run()
                t = time.monotonic()
                poses, meta = run()
                rec = dict(
                    method=method,
                    sequence=name,
                    start=start,
                    frames=[f.name for f in files],
                    centres=poses,
                    elapsed=time.monotonic() - t,
                    rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    **meta,
                )
                print(
                    name, start, len(poses), rec["elapsed"], rec["rss_mib"], flush=True
                )
                (out / f"{name}_{start}_{method}.json").write_text(
                    json.dumps(rec, allow_nan=False)
                )


if __name__ == "__main__":
    main(sys.argv[1])
