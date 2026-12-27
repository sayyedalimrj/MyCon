from pathlib import Path
import base64, json
from plyfile import PlyData
import numpy as np


def viewer(root, out):
    w = np.load(out / "final.npz")
    p, c, d, ix = [w[k] for k in ["p", "c", "d", "ix"]]
    v = PlyData.read(str(out / "Room13_R8_Merged_m.ply"))["vertex"]
    r = np.stack([v[k][ix] for k in "xyz"], 1)
    if not np.allclose(np.linalg.norm(p - r, axis=1), d, atol=1e-6):
        raise ValueError("index mismatch")
    a = np.zeros((len(p), 10), np.uint8)
    a[:, :6] = np.round(p * 1000).astype("<i2").view("u1").reshape(-1, 6)
    a[:, 6:9] = c
    a[:, 9] = np.digitize(d, [0.05, 0.10])
    s = Path(__file__).with_name("view.html").read_text()
    s = (
        s.replace("COUNT", f"{len(p):,}")
        .replace("BOXES", (root / "solids.json").read_text().replace("<", r"\u003c"))
        .replace(
            "ORIGIN",
            base64.b64encode(np.round(r * 1000).astype("<i2").tobytes()).decode(),
        )
        .replace("PAYLOAD", base64.b64encode(a.tobytes()).decode())
    )
    (out / "Room13_R8_3D.html").write_text(s, encoding="utf-8")
    np.save(out / "merged_index.npy", ix)
    (out / "display_qc.json").write_text(
        json.dumps(
            dict(
                points=len(ix),
                displacement_m_p50_p90_max=np.percentile(d, [50, 90, 100]).tolist(),
                measurement=False,
            )
        )
    )
