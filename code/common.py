# 公共工具：图像合成、预处理、指标与绘图风格
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 10,
    "savefig.dpi": 300,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

RNG = np.random.default_rng(20261202)


# 图像合成
def _pink_noise(h, w, beta=2.0, rng=None):
    # 1/f^beta 功率谱随机场
    rng = rng or RNG
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    amp = 1.0 / f ** (beta / 2.0)
    phase = rng.normal(size=(h, w))
    spec = amp * np.exp(1j * 2 * np.pi * phase)
    spec[0, 0] = 0
    img = np.real(np.fft.ifft2(spec))
    return (img - img.mean()) / (img.std() + 1e-8)


def _texture(h, w, freq, orient, rng):
    # 带限噪声纹理：随机中心频率与朝向，模拟表面微结构
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2) + 1e-6
    theta = np.arctan2(fy, fx)
    band = np.exp(-((f - freq) ** 2) / (2 * (0.022 ** 2)))
    band *= np.exp(np.cos(2 * (theta - orient)) / 0.7)
    phase = rng.normal(size=(h, w)) * 2 * np.pi
    spec = band * np.exp(1j * phase)
    t = np.real(np.fft.ifft2(spec))
    return t / (t.std() + 1e-8)


def dead_leaves(size=256, n_shapes=90, rng=None):
    # 纹理化死叶模型：带纹理的遮挡形状，兼具边缘、纹理与尺度统计
    rng = rng or RNG
    img = 0.5 + 0.07 * _pink_noise(size, size, 2.2, rng)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(n_shapes):
        cy, cx = rng.uniform(0, size, 2)
        a, b = rng.uniform(7, 50, 2)
        th = rng.uniform(0, np.pi)
        ry = (yy - cy) * np.cos(th) + (xx - cx) * np.sin(th)
        rx = -(yy - cy) * np.sin(th) + (xx - cx) * np.cos(th)
        m = (ry / a) ** 2 + (rx / b) ** 2 <= 1
        lvl = rng.uniform(0.15, 0.85)
        tex = _texture(size, size, rng.uniform(0.05, 0.22), rng.uniform(0, np.pi), rng)
        patch = lvl + rng.uniform(0.05, 0.16) * tex
        img[m] = patch[m]
    img = ndimage.gaussian_filter(img, 0.6)
    img += rng.normal(scale=0.008, size=img.shape)
    return np.clip(img, 0, 1)


def make_scene(size=(192, 256), cond="color", n_dist=6, rng=None):
    # 合成 pop-out 场景：低对比纹理背景 + 同质干扰项 + 唯一目标
    rng = rng or RNG
    h, w = size
    bg = 0.45 + 0.09 * ndimage.gaussian_filter(_pink_noise(h, w, 2.2, rng), 1.2)
    img = np.clip(bg, 0, 1)
    yy, xx = np.mgrid[0:h, 0:w]

    def blob(cy, cx, ry, rx, ang):
        u = (yy - cy) * np.cos(ang) + (xx - cx) * np.sin(ang)
        v = -(yy - cy) * np.sin(ang) + (xx - cx) * np.cos(ang)
        return (u / ry) ** 2 + (v / rx) ** 2 <= 1

    pos = []
    for _ in range(n_dist + 1):
        for _try in range(80):
            cy, cx = rng.uniform(34, h - 34), rng.uniform(34, w - 34)
            if all((cy - p[0]) ** 2 + (cx - p[1]) ** 2 > 60 ** 2 for p in pos):
                pos.append((cy, cx))
                break

    mask = np.zeros((h, w), np.float32)
    for k, (cy, cx) in enumerate(pos):
        m = blob(cy, cx, 15, 15, rng.uniform(0, np.pi))
        if cond == "intensity":
            img[m] = 0.93 if k == 0 else 0.42
        elif cond == "color":
            img[m] = 0.46
        else:  # orientation：目标水平条纹，干扰为垂直条纹
            tex = 0.46 + (0.20 if k == 0 else 0.14) * np.sin((yy if k == 0 else xx) * np.pi / 3.0)
            img[m] = np.clip(tex, 0, 1)[m]
        if k == 0:
            mask = m.astype(np.float32)

    rgb = np.stack([img] * 3, -1)
    if cond == "color":
        sel = mask > 0.5
        rgb[sel] = np.array([0.88, 0.16, 0.14], np.float32)
    return rgb.astype(np.float32), ndimage.gaussian_filter(mask, 5.0)


def to_gray(img):
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)


# 指标
def auc_score(sal, mask):
    # ROC 曲线下面积：显著图区分目标/背景的能力
    s = sal.ravel().astype(np.float64)
    m = mask.ravel() > 0.5
    if m.sum() == 0 or m.sum() == m.size:
        return np.nan
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1)
    n1, n0 = m.sum(), (~m).sum()
    return (ranks[m].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def nss_score(sal, mask):
    z = (sal - sal.mean()) / (sal.std() + 1e-8)
    m = mask > 0.5
    return float(z[m].mean()) if m.any() else np.nan


def kurtosis(x):
    x = x.ravel().astype(np.float64)
    x = x - x.mean()
    return float((x ** 4).mean() / ((x ** 2).mean() ** 2 + 1e-12))


def lifetime_sparsity(x, thr=0.1):
    # 生命周期稀疏度：响应低于自身峰值 thr 比例的时间/样本占比
    x = x.reshape(x.shape[0], -1)
    peak = x.max(1, keepdims=True) + 1e-12
    return float((x < thr * peak).mean())


def dog_kernel(k=2, sigma_e=1.2, sigma_i=1.6, normalize=True):
    # 5x5 中心-外周核；离散化后减去均值以保证零直流增益
    ax = np.arange(-k, k + 1, dtype=float)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    r2 = yy ** 2 + xx ** 2
    g = lambda s: np.exp(-r2 / (2 * s ** 2)) / (2 * np.pi * s ** 2)
    kern = g(sigma_e) - g(sigma_i)
    kern -= kern.mean()
    if normalize:
        kern = kern / kern[k, k]
    return kern.astype(np.float32)


def surround_modulate(maps, kern):
    # 对每张特征图做横向连接的 DoG 调制（论文式 3）
    return np.stack([ndimage.convolve(m, kern, mode="nearest") for m in maps])


def n_normalize(m, iters=3):
    # Itti 的 N(·)：局部极大增强 + 全局抑制
    m = m - m.min()
    if m.max() < 1e-12:
        return m
    m = m / m.max()
    for _ in range(iters):
        m = np.maximum(m - ndimage.uniform_filter(m, 9) * 0.5, 0)
        m = ndimage.gaussian_filter(m, max(m.shape) / 60.0)
        if m.max() > 0:
            m = m / m.max()
    return m


def resize_same(m, shape):
    zy, zx = shape[0] / m.shape[0], shape[1] / m.shape[1]
    return ndimage.zoom(m, (zy, zx), order=1)


def savefig(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)
