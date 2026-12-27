"""Orthographic RGB evidence from unsnapped measurements only."""

import cv2, numpy as np
from plyfile import PlyData
from pathlib import Path
import json


def views(out):
    v = PlyData.read(str(out / "Room13_R8_Merged_m.ply"))["vertex"]
    x, y, z = [v[k] for k in "xyz"]
    c = np.column_stack([v[k] for k in ["blue", "green", "red"]])
    cards = []
    for key, u, h, d, W, H in [
        ("A06", y, z, x, 4.105, 3.21),
        ("A07", x, z, y, 2.9, 3.21),
        ("A08", 4.105 - y, z, 2.9 - x, 4.105, 3.21),
        ("A09", 2.9 - x, z, 4.105 - y, 2.9, 3.21),
        ("A01", x, y, z, 2.9, 4.105),
        ("A03", x, y, 3.45 - z, 2.9, 4.105),
    ]:
        ok = (abs(d) < 0.18) & (u >= 0) & (h >= 0) & (u < W) & (h < H)
        i = np.flatnonzero(ok)
        i = i[np.argsort(-abs(d[i]))]
        a = np.zeros((int(H * 200) + 1, int(W * 200) + 1, 3), "uint8")
        a[-1 - (h[i] * 200).astype(int), (u[i] * 200).astype(int)] = c[i]
        cv2.imwrite(str(out / (key + ".png")), a)
        b = cv2.resize(a, (390, 340), interpolation=cv2.INTER_AREA)
        cv2.putText(b, key, (10, 30), 0, 0.8, (0, 220, 255), 2)
        cards.append(b)
    cv2.imwrite(
        str(out / "evidence.jpg"),
        np.vstack((np.hstack(cards[:3]), np.hstack(cards[3:]))),
    )


if __name__ == "__main__":
    views(Path.cwd())
