from common import *
from scipy.ndimage import label

out.mkdir(exist_ok=True, parents=True)
a, b = read(1)
d, e = read(2)
M = np.load("M.npy")
p = np.vstack((a @ M[:3, :3].T + M[:3, 3], d))
c = np.vstack((b, e))


def voxel(p, h):
    k = np.floor(p / h).astype(np.int64)
    return np.unique(k[:, 0] * 10**8 + k[:, 1] * 10**4 + k[:, 2], return_index=True)[1]


from scale import apply

p = apply(p, np.load("H.npy"))
save("Room13_R8_Merged_m.ply", p, c)
ix = np.random.default_rng(42).permutation(len(p))
ix = ix[voxel(p[ix], 0.008)]
p = p[ix]
c = c[ix]
print(len(p), flush=True)
tree = cKDTree(p)
norm = []
for t in np.array_split(p, 40):
    dist, i = tree.query(t, 18, workers=4)
    r = p[i]
    r -= r.mean(1, keepdims=True)
    s, n = np.linalg.eigh(r.transpose(0, 2, 1) @ r)
    norm.append(np.c_[abs(n[:, :, 0]), dist[:, -1], s[:, 0] / s[:, 1].clip(1e-10)])
np.savez("work", p=p, c=c, n=np.vstack(norm), ix=ix)
