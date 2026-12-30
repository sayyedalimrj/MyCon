"""Cross-instrument stability, without treating either sensor as reference."""

from pathlib import Path
import csv, gzip, sys


def read(p):
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cross(root):
    path = root / "observations.csv.gz"
    data = read(path if path.exists() else root / "observations.csv")

    def get(n):
        return {
            d["guid"]: d for d in data if d["split"] == "uc2" and int(d["scene"]) == n
        }

    pairs = []
    for scan in read(root / "scans.csv"):
        if scan["split"] != "uc2" or scan["method"] != "photogrammetry":
            continue
        for other in read(root / "scans.csv"):
            if (
                other["split"] != "uc2"
                or other["method"] != "terrestrial_laser_scanning"
                or other["pm"] != scan["pm"]
            ):
                continue
            p, q = get(int(scan["scene"])), get(int(other["scene"]))
            assert p.keys() == q.keys() and p
            pairs.append((int(scan["pm"]), p, q))
    out = []
    for phase, p, q in pairs:
        for name, rows in [("photo", [p]), ("tls", [q]), ("consensus", [p, q])]:
            for mm in [(75,), (50, 75, 100)]:
                disputed = all_disputed = accepted = fp = fn = positive = 0
                for k in sorted(p):
                    calls = {float(x[k]["s" + str(m)]) >= 0.5 for x in rows for m in mm}
                    all_disputed += p[k]["truth"] != q[k]["truth"]
                    if len(calls) != 1:
                        continue
                    value = calls.pop()
                    accepted += 1
                    positive += value
                    if p[k]["truth"] != q[k]["truth"]:
                        disputed += 1
                        continue
                    truth = int(p[k]["truth"])
                    fp += int(value and not truth)
                    fn += int(not value and truth)
                out.append(
                    dict(
                        phase=phase,
                        method=name,
                        grid=len(mm),
                        N=len(p),
                        reported=accepted,
                        positive=positive,
                        fp=fp,
                        fn=fn,
                        ambiguous=disputed,
                        all_disputed=all_disputed,
                    )
                )
    return out


if __name__ == "__main__":
    a = cross(Path(sys.argv[1]))
    w = csv.DictWriter(sys.stdout, a[0])
    w.writeheader()
    w.writerows(a)
