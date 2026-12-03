# 第三阶段：基于稀疏特征图与环绕调制的多通道显著性图（Itti 架构的类脑改写）
import numpy as np
from scipy import ndimage
from common import n_normalize, resize_same
from surround import feature_maps, apply_sm

N_ORI = 4      # 朝向通道数
CS_PAIRS = [(1, 3), (1, 4), (2, 4), (2, 5)]


def gabor_bank(n_ori=4, wavelength=7.0, size=15, phases=(0, np.pi / 2)):
    yy, xx = np.mgrid[0:size, 0:size] - (size - 1) / 2
    bank = []
    for k in range(n_ori):
        th = k * np.pi / n_ori
        u = xx * np.cos(th) + yy * np.sin(th)
        v = -xx * np.sin(th) + yy * np.cos(th)
        env = np.exp(-(u ** 2 + 0.35 * v ** 2) / (2 * (size / 6.0) ** 2))
        for ph in phases:
            g = env * np.cos(2 * np.pi * u / wavelength + ph)
            g -= g.mean()
            bank.append(g / (np.linalg.norm(g) + 1e-9))
    return bank


def pyramid(m, levels=7):
    p = [m.astype(np.float32)]
    for _ in range(levels - 1):
        p.append(ndimage.gaussian_filter(p[-1], 1.0)[::2, ::2])
    return p


def center_surround(pyr, pairs=CS_PAIRS, shape=None):
    shape = shape or pyr[4].shape
    maps = []
    for c, s in pairs:
        if s < len(pyr):
            d = np.abs(resize_same(pyr[c], shape) - resize_same(pyr[s], shape))
            maps.append(d)
    return maps


def orient_groups(maps, ang, n_ori=N_ORI):
    # 按字典原子的偏好朝向把响应图分组求和，得到朝向能量图
    bins = np.floor((ang % np.pi) / (np.pi / n_ori)).astype(int) % n_ori
    return [maps[..., bins == k].sum(-1) if (bins == k).any() else np.zeros(maps.shape[:2], np.float32)
            for k in range(n_ori)]


def color_channels(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    sat = np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0)
    rg = np.abs(r - g) * sat
    by = np.abs(b - (r + g) / 2.0) * sat
    return rg.astype(np.float32), by.astype(np.float32)


def _conspicuity(map_list):
    if not map_list:
        return np.zeros((1, 1), np.float32)
    return sum(n_normalize(m) for m in map_list)


def saliency(rgb, gray, atoms, ang, sm_kernel, variant="full", use_sm=None, return_parts=False):
    # variant: classic(解析 Gabor) / sc(学习字典) / full(sc + 环绕调制)
    if use_sm is None:
        use_sm = variant == "full"
    small = gray
    shape = pyramid(small)[2].shape

    i_map = _conspicuity(center_surround(pyramid(small), shape=shape))
    rg, by = color_channels(rgb)
    c_map = _conspicuity(center_surround(pyramid(rg), shape=shape) +
                         center_surround(pyramid(by), shape=shape))

    if variant == "classic":
        bank = gabor_bank()
        ori = np.stack([np.maximum(ndimage.convolve(small, g, mode="nearest"), 0) for g in bank], -1)
        ori = np.stack([ori[..., 2 * k] + ori[..., 2 * k + 1] for k in range(N_ORI)], -1)
    else:
        fmap = feature_maps(small, atoms, stride=1)
        if use_sm:
            fmap = apply_sm(fmap, sm_kernel)
        ori = np.stack(orient_groups(fmap, ang), -1)

    o_maps = []
    for k in range(N_ORI):
        o_maps += center_surround(pyramid(ori[..., k]), shape=shape)
    o_map = _conspicuity(o_maps)

    parts = {"I": i_map, "C": c_map, "O": o_map}
    chans = [n_normalize(i_map), n_normalize(c_map), n_normalize(o_map)]

    if variant != "classic":
        energy = fmap.sum(-1)
        s_map = _conspicuity(center_surround(pyramid(energy), shape=shape))
        parts["S"] = s_map
        chans.append(n_normalize(s_map))

    sal = sum(n_normalize(c) for c in chans) / len(chans)
    sal = ndimage.gaussian_filter(sal, max(sal.shape) / 90.0)
    sal = resize_same(sal, gray.shape)
    if return_parts:
        return sal, parts
    return sal


def coarse_to_fine(rgb, gray, atoms, ang, kern, frac=0.09, strategy="feedback", rng=None):
    # 半分辨率图占四分之一像素，峰顶决定精算窗口落点，窗内按全分辨率重算后取最大融合
    ds = 2
    sal_c = saliency(rgb[::ds, ::ds], gray[::ds, ::ds], atoms, ang, kern, variant="full")
    sal_c = resize_same(sal_c, gray.shape)
    sal_c = sal_c / (sal_c.max() + 1e-9)
    h, w = gray.shape
    win = max(24, int(round(np.sqrt(frac * h * w))))
    if strategy == "center":
        cy, cx = h / 2.0, w / 2.0
    elif strategy == "random":
        rng = rng or np.random.default_rng(0)
        cy, cx = rng.uniform(win / 2.0, h - win / 2.0), rng.uniform(win / 2.0, w - win / 2.0)
    else:
        cy, cx = np.unravel_index(np.argmax(sal_c), sal_c.shape)
    r0 = int(np.clip(round(cy - win / 2.0), 0, h - win))
    c0 = int(np.clip(round(cx - win / 2.0), 0, w - win))
    sub = saliency(rgb[r0:r0 + win, c0:c0 + win], gray[r0:r0 + win, c0:c0 + win],
                   atoms, ang, kern, variant="full")
    sub = sub / (sub.max() + 1e-9)
    sal = sal_c.copy()
    sal[r0:r0 + win, c0:c0 + win] = np.maximum(sal_c[r0:r0 + win, c0:c0 + win], sub)
    cost = 1.0 / (ds * ds) + frac
    return sal, (r0, c0, win), cost


def scanpath(sal, n=5, sigma=None):
    # 胜者全取 + 返回抑制：模拟注意焦点的转移
    sigma = sigma or max(sal.shape) / 12.0
    s = sal.copy()
    pts = []
    yy, xx = np.mgrid[0:sal.shape[0], 0:sal.shape[1]]
    for _ in range(n):
        idx = np.unravel_index(np.argmax(s), s.shape)
        pts.append(idx)
        s *= 1 - np.exp(-(((yy - idx[0]) ** 2 + (xx - idx[1]) ** 2) / (2 * sigma ** 2)))
        s = ndimage.gaussian_filter(s, 2.0)
    return pts
