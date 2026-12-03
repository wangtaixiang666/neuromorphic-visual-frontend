# 主实验脚本：字典学习、环绕调制、显著性消融、反馈与算力分配
# 用法：python experiments.py 跑全流程；python experiments.py e1 e2 只跑指定环节
import json
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

from common import (make_scene, to_gray, auc_score, nss_score, kurtosis, dog_kernel,
                    savefig, RNG)
from sparse_coding import (build_images, extract_patches, learn, atom_orientation,
                           encode, pca_basis, reconstruction_curve, code_stats)
from surround import feature_maps, apply_sm, population_stats, redundancy_curve, kernel_response
from saliency import saliency, scanpath, gabor_bank, coarse_to_fine

FIG = "../figures"
RES = "../results"
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def get_atoms(force=False):
    path = os.path.join(RES, "atoms.npz")
    if os.path.exists(path) and not force:
        z = np.load(path)
        return z["atoms"], z["ang"], z["coh"], z["curve"]
    imgs = build_images(28)
    x = extract_patches(imgs)
    atoms, curve = learn(x)
    ang, coh = atom_orientation(atoms)
    np.savez(path, atoms=atoms, ang=ang, coh=coh, curve=curve)
    return atoms, ang, coh, curve


# E1 稀疏编码
def exp_dictionary(atoms, ang, coh):
    imgs = build_images(6, seed=99)
    xt = extract_patches(imgs, max_n=4000)
    xc = xt - xt.mean(1, keepdims=True)
    xc /= np.linalg.norm(xc, axis=1, keepdims=True) + 1e-6
    c = encode(xc, atoms, n_iter=300, lam=0.15)
    pcs = pca_basis(xc, atoms.shape[1])

    stats = {
        "sc": code_stats(c),
        "pca": code_stats(pcs),
        "coherence_mean": float(coh.mean()),
        "coherence_gt0.5": float((coh > 0.5).mean()),
        "n_atoms": int(atoms.shape[1]),
    }
    curve = reconstruction_curve(xt, atoms)

    fig = plt.figure(figsize=(10.4, 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.95, 1, 1], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    n_show, cols = 36, 6
    p = int(np.sqrt(atoms.shape[0]))
    for i in range(n_show):
        r, cidx = divmod(i, cols)
        g = atoms[:, i].reshape(p, p)
        m = np.abs(g).max()
        sub = ax.inset_axes([cidx / cols, 1 - (r + 1) / (n_show // cols), 0.94 / cols,
                             0.94 / (n_show // cols)])
        sub.imshow(g, cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
        sub.set_xticks([]); sub.set_yticks([])
        for s in sub.spines.values():
            s.set_visible(False)
    ax.set_title("(a) 学到的字典（按能量排序，前 36 个）", fontsize=12, y=1.02)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(np.degrees(ang), bins=18, range=(0, 180), color="#4C72B0", alpha=.85)
    ax2.set_xlabel("偏好朝向 / 度"); ax2.set_ylabel("原子数")
    ax2.set_title("(b) 朝向分布", fontsize=12)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(coh, bins=15, color="#DD8452", alpha=.85)
    ax3.set_xlabel("朝向相干度"); ax3.set_ylabel("原子数")
    ax3.set_title("(c) 朝向选择性", fontsize=12)
    fig.tight_layout()
    savefig(fig, f"{FIG}/fig2_dictionary.png")
    return stats, curve


# E2 环绕调制
def exp_surround(atoms, ang, kern):
    scene, _ = make_scene(cond="color")
    gray = to_gray(scene)
    fm = feature_maps(gray, atoms, stride=2)
    fm_sm = apply_sm(fm, kern)

    st_raw = population_stats(fm)
    st_sm = population_stats(fm_sm)
    red = redundancy_curve(fm, fm_sm)
    freq, prof = kernel_response(kern)
    peak = freq[int(np.argmax(prof[1:])) + 1]

    fig = plt.figure(figsize=(10.4, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.15, 1.1], wspace=0.36)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(kern, cmap="RdBu_r")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 5×5 环绕调制核", fontsize=12, y=1.0)
    sub = ax.inset_axes([0.52, 0.04, 0.46, 0.40])
    sub.plot(freq, prof / prof.max(), color="#4C72B0", lw=1.2)
    sub.axvline(peak, ls=":", color="#C44E52", lw=1.0)
    sub.set_xticks([]); sub.set_yticks([])
    sub.set_facecolor("white")
    ax.text(0.5, -0.10, "中心 1.0，十字 0.5，四角负；直流增益 0",
            transform=ax.transAxes, ha="center", fontsize=9, color="#444444")

    ax = fig.add_subplot(gs[0, 1])
    ax.bar(range(len(red["means"])), red["means"], yerr=red["sems"], capsize=2,
           color=["#55A868" if m < 0 else "#C44E52" for m in red["means"]],
           edgecolor="white")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(range(len(red["means"])))
    ax.set_xticklabels([f"{c:.2f}" for c in red["centers"]], fontsize=8.5, rotation=30)
    ax.set_xlabel("邻域/中心 响应比"); ax.set_ylabel("抑制比 SR")
    ax.set_title(f"(b) 冗余抑制（ρ = {red['spearman']:.2f}）", fontsize=12)
    ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(3); w = 0.36
    raw = [st_raw["kurtosis"] / 12, st_raw["sparsity"], st_raw["mean_abs_corr"]]
    sm = [st_sm["kurtosis"] / 12, st_sm["sparsity"], st_sm["mean_abs_corr"]]
    ax.bar(x - w / 2, raw, w, label="调制前", color="#B0B0B0", edgecolor="white")
    ax.bar(x + w / 2, sm, w, label="调制后", color="#4C72B0", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(["峰度/12", "稀疏度", "平均|相关|"], fontsize=10)
    ax.set_title("(c) 群体活动统计", fontsize=12)
    ax.legend(fontsize=9, loc="upper right", frameon=True, framealpha=.9,
              edgecolor="none"); ax.grid(axis="y", alpha=.25)

    fig.tight_layout()
    savefig(fig, f"{FIG}/fig3_surround.png")
    return {"stats_raw": st_raw, "stats_sm": st_sm, "redundancy": red,
            "kernel_peak_freq": float(peak), "kernel_sum": float(kern.sum())}


# E3 显著性
def exp_saliency(atoms, ang, kern, n_scene=12):
    variants = ["classic", "sc", "full"]
    conds = ["intensity", "color", "orientation"]
    rows = []
    examples = {}
    for cond in conds:
        for s in range(n_scene):
            rgb, mask = make_scene(cond=cond)
            g = to_gray(rgb)
            for v in variants:
                sal = saliency(rgb, g, atoms, ang, kern, variant=v)
                pts = scanpath(sal, 3)
                hit1 = float(mask[pts[0]] > 0.5)
                hit3 = float(any(mask[p] > 0.5 for p in pts))
                rows.append({"cond": cond, "scene": s, "variant": v,
                             "auc": auc_score(sal, mask), "nss": nss_score(sal, mask),
                             "hit1": hit1, "hit3": hit3})
                if s < 2:
                    examples[(cond, s, v)] = (rgb, mask, sal, pts)

    agg = {}
    for c in conds + ["all"]:
        for v in variants:
            sel = [r for r in rows if (c == "all" or r["cond"] == c) and r["variant"] == v]
            agg[f"{c}|{v}"] = {
                "auc": float(np.mean([r["auc"] for r in sel])),
                "auc_std": float(np.std([r["auc"] for r in sel])),
                "nss": float(np.mean([r["nss"] for r in sel])),
                "hit1": float(np.mean([r["hit1"] for r in sel])),
                "hit3": float(np.mean([r["hit3"] for r in sel])),
            }

    # 消融结果由表 3 承载，不再单独出图
    seeds = {"intensity": 1, "color": 28, "orientation": 1}
    labels = {"intensity": "亮度", "color": "颜色", "orientation": "朝向"}
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 5.9))
    for r, cond in enumerate(conds):
        rgb, mask = make_scene(cond=cond, rng=np.random.default_rng(seeds[cond]))
        g = to_gray(rgb)
        sal_c = saliency(rgb, g, atoms, ang, kern, variant="classic")
        sal_f = saliency(rgb, g, atoms, ang, kern, variant="full")
        pts = scanpath(sal_f, 3)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(labels[cond], fontsize=12)
        axes[r, 1].imshow(sal_c, cmap="inferno")
        axes[r, 2].imshow(sal_f, cmap="inferno")
        axes[r, 2].plot([p[1] for p in pts], [p[0] for p in pts], "o-",
                        color="#7FE3FF", ms=5, lw=1.4)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    for ax, t in zip(axes[0], ["输入场景", "Itti 基线显著图", "本文模型 + 注视序列"]):
        ax.set_title(t, fontsize=12)
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.2)
    savefig(fig, f"{FIG}/fig4_qualitative.png")

    return {"rows": rows, "agg": agg}


# E4 反馈与算力分配
def exp_feedback(atoms, ang, kern, n_scene=12):
    conds = ["intensity", "color", "orientation"]
    strategies = ["center", "random", "feedback", "full"]
    rows, demo = [], {}
    for cond in conds:
        for s in range(n_scene):
            rgb, mask = make_scene(cond=cond, rng=np.random.default_rng(700 + s))
            g = to_gray(rgb)
            ys, xs = np.nonzero(mask > 0.5)
            cy, cx = float(ys.mean()), float(xs.mean())
            for st in strategies:
                if st == "full":
                    sal, box, cost = saliency(rgb, g, atoms, ang, kern, variant="full"), None, 1.0
                else:
                    sal, box, cost = coarse_to_fine(rgb, g, atoms, ang, kern, frac=0.09,
                                                    strategy=st, rng=np.random.default_rng(s))
                pts = scanpath(sal, 3)
                inside = True if box is None else (
                    box[0] <= cy < box[0] + box[2] and box[1] <= cx < box[1] + box[2])
                rows.append({"cond": cond, "scene": s, "strategy": st,
                             "auc": auc_score(sal, mask), "nss": nss_score(sal, mask),
                             "hit1": float(mask[pts[0]] > 0.5),
                             "hit3": float(any(mask[p] > 0.5 for p in pts)),
                             "inside": float(inside), "cost": cost})
                if cond == "orientation" and s == 0:
                    demo[st] = (rgb, mask, sal, box)

    keys = ("auc", "nss", "hit1", "hit3", "inside", "cost")
    agg = {}
    for st in strategies:
        sel = [r for r in rows if r["strategy"] == st]
        agg[st] = {k: float(np.mean([r[k] for r in sel])) for k in keys}
    for c in conds:
        for st in strategies:
            sel = [r for r in rows if r["strategy"] == st and r["cond"] == c]
            agg[f"{c}|{st}"] = {k: float(np.mean([r[k] for r in sel])) for k in keys}

    fig = plt.figure(figsize=(10.4, 3.4))
    ax = fig.add_subplot(1, 3, 1)
    rgb, mask, sal, box = demo["feedback"]
    ax.imshow(rgb)
    ax.add_patch(plt.Rectangle((box[1], box[0]), box[2], box[2], fill=False, ec="#C44E52", lw=1.6))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 粗尺度定位给出的精算窗口", fontsize=12)

    ax = fig.add_subplot(1, 3, 2)
    names = ["center", "random", "feedback"]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, [agg[s]["inside"] for s in names], w, label="目标落入窗口",
           color="#4C72B0", edgecolor="white")
    ax.bar(x + w / 2, [agg[s]["hit1"] for s in names], w, label="首次注视命中",
           color="#DD8452", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(["中心窗", "随机窗", "反馈窗"], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) 同等算力下的覆盖与命中", fontsize=12)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left"); ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(1, 3, 3)
    a, b = demo["center"][2], demo["feedback"][2]
    ax.imshow(np.hstack([a, np.ones((a.shape[0], 4)), b]), cmap="inferno")
    ax.set_title("(c) 中心窗（左）与反馈窗（右）的合成显著图", fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    savefig(fig, f"{FIG}/fig5_feedback.png")

    return {"rows": rows, "agg": agg}


def main(which):
    t0 = time.time()
    atoms, ang, coh, curve = get_atoms()
    print(f"[setup] atoms={atoms.shape} {time.time()-t0:.0f}s")
    kern = dog_kernel()
    summary = {}

    if "e1" in which:
        summary["dict"], rc = exp_dictionary(atoms, ang, coh)
        summary["recon_curve"] = rc.tolist()
        print(f"[e1] {time.time()-t0:.0f}s")
    if "e2" in which:
        summary["surround"] = exp_surround(atoms, ang, kern)
        print(f"[e2] {time.time()-t0:.0f}s")
    if "e3" in which:
        s3 = exp_saliency(atoms, ang, kern)
        summary["saliency"] = s3
        print(f"[e3] {time.time()-t0:.0f}s")
    if "e4" in which:
        summary["feedback"] = exp_feedback(atoms, ang, kern)
        print(f"[e4] {time.time()-t0:.0f}s")

    path = os.path.join(RES, "summary.json")
    old = {}
    if os.path.exists(path):
        old = json.load(open(path, encoding="utf-8"))
    old.update(summary)
    json.dump(old, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", path)


if __name__ == "__main__":
    args = [a.lower() for a in sys.argv[1:]] or ["e1", "e2", "e3", "e4"]
    main(args)
