# 第二阶段：非经典感受野的环绕调制（横向 DoG 连接）及其统计效应
import numpy as np
from scipy import ndimage
from scipy.stats import spearmanr
from common import kurtosis, lifetime_sparsity


def feature_maps(gray, atoms, stride=1, rectify=True):
    # 用学到的字典对整幅图做卷积，得到 V1 简单细胞响应图 (H, W, N)
    p = int(np.sqrt(atoms.shape[0]))
    h, w = gray.shape
    ys = np.arange(0, h - p + 1, stride)
    xs = np.arange(0, w - p + 1, stride)
    out = np.empty((len(ys), len(xs), atoms.shape[1]), np.float32)
    for i in range(atoms.shape[1]):
        r = ndimage.convolve(gray, atoms[:, i].reshape(p, p), mode="nearest")
        r = r[p // 2:p // 2 + h - p + 1, p // 2:p // 2 + w - p + 1]
        out[..., i] = r[np.ix_(ys, xs)]
    return np.maximum(out, 0) if rectify else out


def apply_sm(maps, kern):
    # 逐特征图做 DoG 横向调制，负值截断（保持发放率非负）
    out = np.stack([ndimage.convolve(maps[..., i], kern, mode="nearest")
                    for i in range(maps.shape[-1])], -1)
    return np.maximum(out, 0).astype(np.float32)


def kernel_response(kern, n=96):
    # 环绕核的径向频率响应：验证零直流与带通特性
    k = np.fft.fftshift(np.fft.fft2(kern, s=(n, n)))
    mag = np.abs(k)
    cy = n // 2
    fy, fx = np.mgrid[0:n, 0:n] - cy
    r = np.sqrt(fx ** 2 + fy ** 2).astype(int)
    prof = ndimage.mean(mag, r, index=np.arange(0, cy))
    freq = np.arange(0, cy) / n
    return freq, prof


def redundancy_curve(fm, fm_sm, n_bins=5, rel_thr=0.05):
    # 中心响应相对邻域强度的分箱抑制比：检验冗余抑制与孤立增强
    nb = (ndimage.uniform_filter(fm, size=(5, 5, 1)) * 25 - fm) / 24.0
    r = fm.ravel()
    ratio = (nb.ravel() / (r + 1e-6))
    sr = 1 - fm_sm.ravel() / (r + 1e-6)
    mask = (r > rel_thr * r.max()) & (ratio < 3) & np.isfinite(sr)
    edges = np.quantile(ratio[mask], np.linspace(0, 1, n_bins + 1))
    centers, means, sems = [], [], []
    for i in range(n_bins):
        sel = mask & (ratio >= edges[i]) & (ratio <= edges[i + 1])
        centers.append(float(ratio[sel].mean()))
        means.append(float(sr[sel].mean()))
        sems.append(float(sr[sel].std() / np.sqrt(max(sel.sum(), 1))))
    rho = float(spearmanr(ratio[mask], sr[mask]).statistic)
    return {"centers": centers, "means": means, "sems": sems,
            "spearman": rho, "suppressed_frac": float((sr[mask] > 0).mean())}


def population_stats(maps, n_sample=4000, rng=None):
    # 稀疏度、峰度、成对相关：衡量编码效率
    rng = rng or np.random.default_rng(0)
    flat = maps.reshape(-1, maps.shape[-1])
    idx = rng.integers(0, len(flat), min(n_sample, len(flat)))
    sample = flat[idx]
    corr = np.corrcoef(sample.T)
    iu = np.triu_indices_from(corr, 1)
    return {
        "kurtosis": float(np.mean([kurtosis(sample[:, i]) for i in range(sample.shape[1])])),
        "sparsity": lifetime_sparsity(sample.T),
        "mean_abs_corr": float(np.nanmean(np.abs(corr[iu]))),
        "mean_rate": float(sample.mean()),
    }
