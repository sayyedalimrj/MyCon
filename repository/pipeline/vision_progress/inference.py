"""One VLM request per unique crop. State is bound to bytes, model and prompt."""

import argparse, json, time, concurrent.futures
from pathlib import Path
from .models import generate, Clip, digest


def classify(
    files, classes, port, model_id, cache, clip=None, workers=2, definitions=False
):
    cache.mkdir(exist_ok=True, parents=True)
    signature = digest(
        (model_id + json.dumps(classes, sort_keys=True) + str(definitions)).encode()
        + Path(__file__).with_name("models.py").read_bytes()
    )

    def one(path):
        data = path.read_bytes()
        sha = digest(data)
        result = cache / (signature + "-" + sha + ".json")
        if result.exists():
            return json.loads(result.read_text())
        for i in range(3):
            try:
                pred = generate(data, classes, port, definitions=definitions)
                pred.update(sha256=sha, model=model_id, signature=signature)
                temp = result.with_suffix(".tmp")
                temp.write_text(json.dumps(pred))
                temp.replace(result)
                return pred
            except Exception as ex:
                print("inference failed", i + 1, repr(ex), flush=True)
                time.sleep(i + 1)
        raise RuntimeError(
            "No valid local VLM result. No cached human labels were used."
        )

    files = list(files)
    unique = {digest(f.read_bytes()): f for f in files}
    records = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(one, unique.values())):
            records[r["sha256"]] = r
            print(i + 1, len(unique), r["label"], r["cue"], flush=True)
    if clip:
        scorer = Clip(clip, classes)
        seq = list(unique)
        for j in range(0, len(seq), 6):
            ids = seq[j : j + 6]
            for k, r in zip(ids, scorer.predict([unique[k].read_bytes() for k in ids])):
                records[k]["clip"] = r
    return {f.name: records[digest(f.read_bytes())] for f in files}


def vocabulary(path=None):
    return json.loads(
        (path or Path(__file__).with_name("classes.json")).read_text(encoding="utf8")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--port", type=int, default=8189)
    p.add_argument("--model-id", required=True)
    p.add_argument("--clip", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    r = classify(
        sorted(a.images.glob("*.jpg")),
        vocabulary(),
        a.port,
        a.model_id,
        a.out / "cache",
        a.clip,
    )
    (a.out / "predictions.json").write_text(json.dumps(r, indent=2))
