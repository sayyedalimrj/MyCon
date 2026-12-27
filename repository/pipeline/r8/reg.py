from common import *

p, c = read(1)
q, d = read(2)
rng = np.random.default_rng(42)


def down(p, h):
    k = np.floor(p / h).astype(np.int64)
    return p[
        np.unique(k[:, 0] * 10**8 + k[:, 1] * 10**4 + k[:, 2], return_index=True)[1]
    ].astype(float)


def split(p):
    t = rng.permutation(len(p))
    return down(p[t[min(500000, len(t) // 3) :]], 0.027), p[
        t[: min(500000, len(t) // 3)]
    ]


a, u = split(p)
b, v = split(q)
tree = cKDTree(b)
idx = tree.query(b, 16, workers=4)[1]
z = b[idx]
z -= z.mean(1, keepdims=True)
s, n = np.linalg.eigh(z.transpose(0, 2, 1) @ z)
V = n[:, :, 0]
M = np.eye(4)
for w in [0.11] * 6 + [0.075] * 5 + [0.045] * 5:
    t = a @ M[:3, :3].T + M[:3, 3]
    dist, i = tree.query(t, workers=4)
    ok = (dist < w) & (s[i, 0] < 0.16 * s[i, 1])
    x = t[ok]
    j = i[ok]
    N = V[j]
    y = ((b[j] - x) * N).sum(1)
    D = np.c_[np.cross(x, N), N]
    k = np.sqrt(1 / (1 + (y / (w * 0.4)) ** 2))
    h = np.linalg.lstsq(D * k[:, None], y * k, rcond=None)[0]
    F = np.eye(4)
    F[:3, :3] = Rotation.from_rotvec(h[:3]).as_matrix()
    F[:3, 3] = h[3:]
    M = F @ M
print(M)


def score(X, Y):
    r = cKDTree(Y).query(X[::6], workers=4)[0]
    return [float((r < t).mean()) for t in (0.02, 0.05, 0.1)] + [float(np.median(r))]


scores = []
for R in [np.eye(4), M]:
    t = u @ R[:3, :3].T + R[:3, 3]
    scores.append([score(t, v), score(v, t)])

from scale import anchors

H, meta = anchors(root / "anchor_points.csv")
before, after = np.asarray(scores)
good = bool(
    (after[:, 3] <= before[:, 3] + 0.002).all()
    and (after[:, 2] > 0.30).all()
    and np.linalg.norm(M[:3, 3]) < 0.5
    and Rotation.from_matrix(M[:3, :3]).magnitude() < 0.25
)
report = dict(
    **meta,
    icp_pass=good,
    part1_to_part2=M.tolist(),
    reference_to_bim=H.tolist(),
    scores=scores,
    split=len(p),
)
Path("registration.json").write_text(json.dumps(report, indent=2))
if not good:
    raise ValueError("Pair alignment failed. Inspect registration.json")
np.save("M", M)
np.save("H", H)
