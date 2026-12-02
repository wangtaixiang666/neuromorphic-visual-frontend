# 第一阶段：在自然图像代理数据上学习过完备稀疏字典（Olshausen-Field 规则）
# 流程：逐块去均值/归一化 -> ZCA 白化 -> ISTA 求稀疏系数 -> 梯度更新字典 -> 回投像素空间
import numpy as np
from scipy import ndimage
from common import dead_leaves, kurtosis, lifetime_sparsity

P = 12
N_ATOM = 192
LAM = 0.25
ETA = 0.12
WHITEN_EPS = 0.1


def build_images(n=28, size=256, seed=7):
    rng = np.random.default_rng(seed)
    return [dead_leaves(size, n_shapes=int(rng.integers(70, 120)), rng=rng) for _ in range(n)]


def extract_patches(images, p=P, stride=5, max_n=26000, rng=None):
    rng = rng or np.random.default_rng(0)
    out = []
    for img in images:
        h, w = img.shape
        for y in range(0, h - p + 1, stride):
            for x in range(0, w - p + 1, stride):
                out.append(img[y:y + p, x:x + p])
    x = np.asarray(out, np.float32).reshape(len(out), -1)
    return x[rng.permutation(len(x))[:max_n]]


def _soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def learn(x, n_atom=N_ATOM, iters=1500, batch=128, ista=40, lam=LAM, eta=ETA, seed=3):
    rng = np.random.default_rng(seed)
    xc = x - x.mean(1, keepdims=True)
    xc /= np.linalg.norm(xc, axis=1, keepdims=True) + 1e-6
    cov = xc.T @ xc / len(xc)
    d, u = np.linalg.eigh(cov)
    d = np.maximum(d, 0)
    eps = WHITEN_EPS * d.mean()
    w = u @ np.diag(1 / np.sqrt(d + eps)) @ u.T
    xw = xc @ w
    xw /= xw.std()

    a = xw[rng.integers(0, len(xw), n_atom)].T.copy()
    a /= np.linalg.norm(a, axis=0, keepdims=True)
    curve = []
    for it in range(iters):
        xb = xw[rng.integers(0, len(xw), batch)]
        L = np.linalg.eigvalsh(a.T @ a).max()
        c = np.zeros((batch, n_atom), np.float32)
        for _ in range(ista):
            c = _soft(c + (xb - c @ a.T) @ a / L, lam / L)
        r = xb - c @ a.T
        a += eta * (r.T @ c) / batch
        a /= np.linalg.norm(a, axis=0, keepdims=True) + 1e-8
        if it % 100 == 0:
            curve.append((it, float((r ** 2).mean()), float((c > 1e-4).mean())))
    atoms = u @ np.diag(np.sqrt(d + eps)) @ u.T @ a
    # 回投后能量极低的原子由白化噪声主导，按能量保留
    energy = np.linalg.norm(atoms, axis=0)
    keep = np.argsort(-energy)[:int(0.72 * n_atom)]
    atoms = atoms[:, keep]
    atoms /= np.linalg.norm(atoms, axis=0, keepdims=True)
    return atoms.astype(np.float32), np.array(curve)


def encode(x, atoms, n_iter=120, lam=LAM):
    L = np.linalg.eigvalsh(atoms.T @ atoms).max()
    c = np.zeros((len(x), atoms.shape[1]), np.float32)
    for _ in range(n_iter):
        c = _soft(c + (x - c @ atoms.T) @ atoms / L, lam / L)
    return c


def orientation_of(atom, p=P):
    g = atom.reshape(p, p)
    gy, gx = np.gradient(g)
    jxx, jyy, jxy = (gx ** 2).sum(), (gy ** 2).sum(), (gx * gy).sum()
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) % np.pi
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-9)
    return float(ang), float(coh)


def atom_orientation(atoms):
    res = [orientation_of(a) for a in atoms.T]
    return np.array([r[0] for r in res]), np.array([r[1] for r in res])


def pca_basis(x, k, eps=1e-6):
    xc = x - x.mean(0, keepdims=True)
    cov = xc.T @ xc / len(xc)
    d, u = np.linalg.eigh(cov)
    idx = np.argsort(-d)[:k]
    return xc @ u[:, idx]


def reconstruction_curve(x, atoms, ks=(2, 5, 10, 20, 40, 80), lam=0.05):
    # 固定系数个数下的重构误差：稀疏过完备码 vs PCA 主成分
    xc = x - x.mean(1, keepdims=True)
    scale = (xc ** 2).sum(1).mean()
    c = encode(xc, atoms, n_iter=300, lam=lam)
    cov = xc.T @ xc / len(xc)
    d, u = np.linalg.eigh(cov)
    u = u[:, np.argsort(-d)]
    out = []
    for k in ks:
        idx = np.argsort(-np.abs(c), axis=1)[:, :k]
        rec = np.zeros_like(c)
        rows = np.arange(len(c))[:, None]
        rec[rows, idx] = c[rows, idx]
        e_sparse = ((xc - rec @ atoms.T) ** 2).sum(1).mean() / scale
        v = u[:, :k]
        rec_pca = (xc @ v) @ v.T
        e_pca = ((xc - rec_pca) ** 2).sum(1).mean() / scale
        out.append((k, e_sparse, e_pca))
    return np.array(out)


def code_stats(c, thr=0.1):
    peak = np.abs(c).max(0, keepdims=True) + 1e-9
    return {
        "kurtosis": float(np.mean([kurtosis(c[:, i]) for i in range(c.shape[1])])),
        "lifetime_sparsity": float((np.abs(c) < thr * peak).mean()),
        "active_frac": float((np.abs(c) > 1e-3).mean()),
    }
