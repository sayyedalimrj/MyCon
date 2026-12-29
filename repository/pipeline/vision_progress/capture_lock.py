"""Bind a reviewed input set before running survey. Verify bytes, not geometric truth."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

KEYS = ("video", "manifest", "raw", "regions", "rules", "weights", "model")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lock(site, captured, files):
    if not site.strip() or set(files) != set(KEYS):
        raise ValueError("Site ID and all seven reviewed inputs required")
    return dict(
        site=site.strip(),
        captured=date.fromisoformat(captured).isoformat(),
        sha256={k: fingerprint(files[k]) for k in KEYS},
    )


def verify(path, files):
    reviewed = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    actual = lock(reviewed["site"], reviewed["captured"], files)
    mismatch = [k for k in KEYS if reviewed["sha256"].get(k) != actual["sha256"][k]]
    if mismatch:
        raise ValueError("Capture input changed: " + ", ".join(mismatch))
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in KEYS + ("output",):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--site", required=True)
    p.add_argument("--captured", required=True)
    args = vars(p.parse_args())
    out = args.pop("output")
    payload = lock(args.pop("site"), args.pop("captured"), args)
    with out.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
