from vis import *
from scipy.ndimage import label

w = np.load("work.npz")
p, c, n, ix = [w[k] for k in ["p", "c", "n", "ix"]]
L = np.array([2.90, 4.105, 3.56])
g = np.minimum(abs(p), abs(p - L))
t = np.array([0.255, 0.26, 0.30])
score = g / t + 0.58 * (1 - n[:, :3])
j = score.argmin(1)
k = np.arange(len(p))
ok = (g[k, j] < t[j]) & (n[:, 3] < 0.067) & (p.min(1) > -0.33) & ((p - L).max(1) < 0.32)
x, y, z = p.T
ok &= ~((j == 0) & (x < 0.4) & (y > 0.24) & (y < 1.09) & (z > 0.06) & (z < 2.22))
ok &= ~((j == 1) & (y > 3.5) & (x > 0.54) & (x < 2.2) & (z > 0.08) & (z < 2.55))
ok &= (n[k, j] > 0.57) | (g[k, j] < 0.09)
i = k[ok]
a = j[i]
q = p[i].copy()
base = L[a] * (q[np.arange(len(i)), a] > L[a] / 2)
res = q[np.arange(len(i)), a] - base
q[np.arange(len(i)), a] = (
    base + np.where(a == 2, np.where(base > 0, 0.36, 0.065), 0.035) * res
)
q = np.maximum(-0.01, np.minimum(q, L + [0.01, 0.01, 0.115]))
valid = np.linalg.norm(q - p[i], axis=1) <= 0.26
q = q[valid]
i = i[valid]
u = voxel(q, 0.0075)
q = q[u]
i = i[u]
h = tuple(np.floor((q + 0.1) / 0.045).astype(int).T)
arr = np.zeros((75, 102, 90), bool)
arr[h] = 1
v = label(arr, np.ones((3, 3, 3)))[0][h]
f = np.bincount(v)[v] >= 320
q = q[f]
i = i[f]
d = np.linalg.norm(q - p[i], axis=1)
print(
    len(q),
    np.percentile(d, [50, 90, 100]),
    np.sum(ix[i] < json.loads(Path("registration.json").read_text())["split"]),
)
save("Room13_R8_Clean_m.ply", q, c[i])
np.savez("final", p=q, c=c[i], d=d, ix=ix[i])


def views(p, c, s):
    x, y, z = p.T
    return np.hstack(
        [
            render(p[m], c[m], az, 22, 600 * s, 550 * s, 99 * s, 1)
            for m, az in [
                ((z < 3.16) & (y < 3.86) & (x < 2.7), 132),
                ((z < 3.16) & (y < 3.86) & (x > 0.18), -133),
            ]
        ]
    )


cv2.imwrite("look.png", views(q, c[i], 1))
cv2.imwrite(str(out / "Room13_R8_Views.png"), views(q, c[i], 2))
