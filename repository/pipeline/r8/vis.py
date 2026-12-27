from common import *


def render(p, c, az=-36, el=26, w=1200, h=1024, scale=180, rad=1):
    t, e = np.deg2rad([az, el])
    u = np.array([np.cos(t), np.sin(t), 0])
    v = np.array([-u[1] * np.sin(e), u[0] * np.sin(e), -np.cos(e)])
    v[:2] *= -1
    d = np.cross(v, u)
    a = (p - [1.45, 2.05, 1.72]) @ np.stack([u, v, d], 1)
    x, y = np.int32(a[:, :2].T * scale + np.array([[w * 0.5], [h * 0.5]]))
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    b = y[ok] * w + x[ok]
    z = a[ok, 2]
    o = np.argsort(z)
    rgb = np.zeros((h * w, 3), "uint8")
    rgb[b[o]] = c[ok][o]
    rgb = rgb.reshape(h, w, 3)
    m = rgb.max(2) == 0
    if rad:
        f = cv2.dilate(rgb, cv2.getStructuringElement(2, (rad * 2 + 1, rad * 2 + 1)))
        rgb[m] = f[m]
    rgb[rgb.max(2) == 0] = [11, 22, 32]
    return rgb[:, :, ::-1]


def voxel(p, h):
    k = np.floor(p / h).astype(np.int64)
    return np.unique(k[:, 0] * 10**8 + k[:, 1] * 10**4 + k[:, 2], return_index=True)[1]
