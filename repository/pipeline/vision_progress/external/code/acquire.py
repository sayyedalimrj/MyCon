"""Fetch CC BY 4.0 RWTH public data. Partial IoC archive is a local cache, never redistribute it."""

import requests, concurrent.futures as cf, time, hashlib, zipfile, os
from pathlib import Path

items = [
    (
        "ref.zip",
        20285732,
        "RefSite3D_v1.0.0.zip",
        2172793209,
        "3ae5c2e54eb5a9e3fb38a060dea2ef1c",
    ),
    ("uc.zip", 20386114, "IoC3D_v1.0.0.zip", 6896313155, None),
    (
        "rw.mp4",
        14755973,
        "RWTH_TARGET-X_D5.2.Video_V.2.mp4",
        1952690961,
        "d609fdec7a0b0d5b29e3fa527ef1384f",
    ),
    (
        "rest.ifc",
        21470658,
        "Restage_IP_ALL_MULTI_001.ifc",
        189817172,
        "45b7223611d7a07e748c608bcbb1767b",
    ),
]


def fetch(item):
    d, id, key, sz, md = item
    url = f"https://zenodo.org/records/{id}/files/{key}"
    marker = Path(d + ".ready")
    if Path(d).exists() and marker.exists() and os.path.getsize(d) == sz:
        return
    if not Path(d).exists():
        with open(d, "wb") as f:
            f.truncate(sz)
    size = 32 * 1024**2

    def part(a):
        m = Path("chunks") / f"{d}_{a}"
        if m.exists():
            with open(d, "rb") as f:
                f.seek(a)
                buf = f.read(size)
            if hashlib.sha256(buf).hexdigest() == m.read_text():
                return
        b = min(a + size, sz) - 1
        for i in range(6):
            try:
                r = requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=90)
                if (
                    r.status_code == 206
                    and len(r.content) == b - a + 1
                    and r.headers.get("Content-Range", "").startswith(f"bytes {a}-{b}/")
                ):
                    with open(d, "r+b") as f:
                        f.seek(a)
                        f.write(r.content)
                    m.write_text(hashlib.sha256(r.content).hexdigest())
                    print(d, a, "ok", flush=True)
                    return
                print(d, a, r.status_code, len(r.content), flush=True)
            except Exception as e:
                print(str(e)[:100], flush=True)
            time.sleep(3 * (i + 1))
        raise ValueError((d, a))

    starts = list(range(0, sz if md else 1665000000, size))
    if md is None:
        starts.append(sz - 4194304)
    with cf.ThreadPoolExecutor(3) as e:
        list(e.map(part, [starts[-1]] + starts[:-1]))
    if md and hashlib.file_digest(open(d, "rb"), "md5").hexdigest() != md:
        raise ValueError(d + " checksum")
    if not md:
        zipfile.ZipFile(d).infolist()
    marker.write_text(md or "sparse: member CRC checked on read")


if __name__ == "__main__":
    Path("chunks").mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(4) as e:
        list(e.map(fetch, items))
