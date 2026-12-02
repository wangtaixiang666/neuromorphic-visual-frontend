# 主实验脚本：字典学习、环绕调制、显著性消融、脉冲实现核算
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
from saliency import saliency, scanpath, gabor_bank
from snn import event_stream, lif_layer, energy_budget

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

    fig = plt.figure(figsize=(10.6, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.55, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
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
    ax.set_title("(a) 学到的字典（按能量排序，前 36 个）", fontsize=12, y=1.0)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(np.degrees(ang), bins=18, range=(0, 180), color="#4C72B0", alpha=.85)
    ax2.set_xlabel("偏好朝向 / 度"); ax2.set_ylabel("原子数")
    ax2.set_title("(b) 朝向分布", fontsize=12)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(coh, bins=15, color="#DD8452", alpha=.85)
    ax3.set_xlabel("朝向相干度"); ax3.set_ylabel("原子数")
    ax3.set_title("(c) 朝向选择性", fontsize=12)

    ax4 = fig.add_subplot(gs[1, 1:])
    ax4.plot(curve[:, 0], curve[:, 1], "o-", label="稀疏编码（过完备）", color="#4C72B0")
    ax4.plot(curve[:, 0], curve[:, 2], "s--", label="PCA 主成分", color="#55A868")
    ax4.set_xlabel("保留系数个数 K"); ax4.set_ylabel("相对重构误差")
    ax4.set_title("(d) 同等系数预算下的重构精度", fontsize=12)
    ax4.legend(frameon=False, fontsize=11); ax4.grid(alpha=.25)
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

    fig = plt.figure(figsize=(10.4, 5.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1, 1], wspace=0.42, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(kern, cmap="RdBu_r")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) 5×5 环绕调制核", fontsize=12)
    ax.set_xlabel("中心 1.0，十字 0.5，四角为负", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(freq, prof / prof.max(), color="#4C72B0")
    ax.axvline(peak, ls=":", color="#C44E52")
    ax.annotate(f"峰值 ≈ {peak:.2f} c/px", (peak, 0.97), xytext=(peak + 0.06, 0.55),
                fontsize=9, color="#C44E52", arrowprops=dict(arrowstyle="-", lw=.8, color="#C44E52"))
    ax.set_xlabel("空间频率 / 周期每像素"); ax.set_ylabel("归一化幅度")
    ax.set_title("(b) 核的频率响应（直流增益为 0）", fontsize=12)
    ax.grid(alpha=.25)

    ax = fig.add_subplot(gs[0, 2])
    ax.bar(range(len(red["means"])), red["means"], yerr=red["sems"], capsize=2,
           color=["#55A868" if m < 0 else "#C44E52" for m in red["means"]],
           edgecolor="white")
    ax.axhline(0, color="black", lw=.8)
    ax.set_xticks(range(len(red["means"])))
    ax.set_xticklabels([f"{c:.2f}" for c in red["centers"]], fontsize=8.5, rotation=30)
    ax.set_xlabel("邻域/中心 响应比（五分位）"); ax.set_ylabel("抑制比 SR")
    ax.set_title(f"(c) 冗余抑制（ρ = {red['spearman']:.2f}）", fontsize=11)
    ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(3); w = 0.36
    raw = [st_raw["kurtosis"] / 12, st_raw["sparsity"], st_raw["mean_abs_corr"]]
    sm = [st_sm["kurtosis"] / 12, st_sm["sparsity"], st_sm["mean_abs_corr"]]
    ax.bar(x - w / 2, raw, w, label="调制前", color="#B0B0B0", edgecolor="white")
    ax.bar(x + w / 2, sm, w, label="调制后", color="#4C72B0", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(["峰度/12", "稀疏度", "平均|相关|"], fontsize=10)
    ax.set_title("(d) 群体活动统计", fontsize=12)
    ax.legend(fontsize=9, loc="upper right", frameon=True, framealpha=.9,
              edgecolor="none"); ax.grid(axis="y", alpha=.25)

    ax = fig.add_subplot(gs[1, 1:])
    e0 = (fm.sum(-1))[:90, :150]
    e1 = (fm_sm.sum(-1))[:90, :150]
    ax.imshow(np.hstack([e0 / e0.max(), e1 / e1.max()]), cmap="magma")
    ax.set_title("(e) 稀疏能量图：调制前（左） / 调制后（右）", fontsize=12)
    ax.axis("off")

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

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))
    x = np.arange(len(conds)); w = 0.26
    colors = {"classic": "#B0B0B0", "sc": "#4C72B0", "full": "#C44E52"}
    names = {"classic": "Itti 基线", "sc": "稀疏编码", "full": "稀疏编码+环绕调制"}
    for k, v in enumerate(variants):
        vals = [agg[f"{c}|{v}"]["auc"] for c in conds]
        errs = [agg[f"{c}|{v}"]["auc_std"] for c in conds]
        axes[0].bar(x + (k - 1) * w, vals, w, yerr=errs, capsize=2,
                    color=colors[v], label=names[v], edgecolor="white")
    axes[0].set_xticks(x); axes[0].set_xticklabels(["亮度", "颜色", "朝向"])
    axes[0].set_ylabel("AUC"); axes[0].set_ylim(0.6, 1.0)
    axes[0].set_title("(a) 三类 pop-out 的检测性能", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].grid(axis="y", alpha=.25)

    for k, v in enumerate(variants):
        vals = [agg[f"{c}|{v}"]["hit3"] for c in conds]
        axes[1].bar(x + (k - 1) * w, vals, w, color=colors[v], edgecolor="white")
    axes[1].set_xticks(x); axes[1].set_xticklabels(["亮度", "颜色", "朝向"])
    axes[1].set_ylabel("前 3 次注视命中率"); axes[1].set_ylim(0, 1.05)
    axes[1].set_title("(b) 注意选择命中率", fontsize=12)
    axes[1].grid(axis="y", alpha=.25)

    for k, v in enumerate(variants):
        vals = [agg[f"{c}|{v}"]["nss"] for c in conds]
        axes[2].bar(x + (k - 1) * w, vals, w, color=colors[v], edgecolor="white")
    axes[2].set_xticks(x); axes[2].set_xticklabels(["亮度", "颜色", "朝向"])
    axes[2].set_ylabel("NSS"); axes[2].set_title("(c) 目标区域标准化显著度", fontsize=12)
    axes[2].grid(axis="y", alpha=.25)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    savefig(fig, f"{FIG}/fig_ablation.png")

    # 定性图：固定随机种子选取样本，保证与正文描述一致
    seeds = {"intensity": 1, "color": 28, "orientation": 1}
    labels = {"intensity": "亮度", "color": "颜色", "orientation": "朝向"}
    fig, axes = plt.subplots(3, 4, figsize=(9.2, 5.3))
    for r, cond in enumerate(conds):
        rgb, mask = make_scene(cond=cond, rng=np.random.default_rng(seeds[cond]))
        g = to_gray(rgb)
        sal_c = saliency(rgb, g, atoms, ang, kern, variant="classic")
        sal_f = saliency(rgb, g, atoms, ang, kern, variant="full")
        pts = scanpath(sal_f, 3)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(labels[cond], fontsize=12)
        axes[r, 1].imshow(mask, cmap="gray")
        axes[r, 2].imshow(sal_c, cmap="inferno")
        axes[r, 3].imshow(sal_f, cmap="inferno")
        axes[r, 3].plot([p[1] for p in pts], [p[0] for p in pts], "o-",
                        color="#7FE3FF", ms=5, lw=1.4)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
    for ax, t in zip(axes[0], ["输入场景", "目标掩膜", "Itti 基线显著图", "本文模型 + 注视序列"]):
        ax.set_title(t, fontsize=12)
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=0.2)
    savefig(fig, f"{FIG}/fig4_qualitative.png")

    return {"rows": rows, "agg": agg}


# E4 脉冲实现
def exp_snn(atoms, ang, kern, n_scene=2):
    conds = ["intensity", "color", "orientation"]
    contrasts = [0.10, 0.16, 0.24]
    records, trace_example = [], None
    for cond in conds:
        for s in range(n_scene):
            rgb, mask = make_scene(cond=cond)
            g = to_gray(rgb)
            ann = saliency(rgb, g, atoms, ang, kern, variant="full")
            for cs in contrasts:
                ev, _ = event_stream(g, n_steps=8, contrast=cs, seed=s + 1)
                density = float(np.mean([(e != 0).mean() for e in ev]))
                keep = (cond == "orientation" and s == 0 and cs == 0.16)
                out = lif_layer(ev, atoms, kern, keep_trace=keep)
                budget = energy_budget(g, atoms, out["n_events"], out["n_feat_spk"],
                                       out["n_relay_spk"], n_steps=8)
                records.append({"cond": cond, "scene": s, "contrast": cs,
                                "density": density,
                                "auc_snn": auc_score(out["acc"], mask),
                                "auc_ann": auc_score(ann, mask),
                                "spike_rate": float(out["rates"].mean()),
                                "energy_ratio": budget["energy_ratio"],
                                "ann_mJ": budget["ann_mJ"], "snn_mJ": budget["snn_mJ"]})
                if keep:
                    trace_example = (rgb, mask, ev, out["trace"], ann, density)

    fig = plt.figure(figsize=(10.4, 3.4))
    ax = fig.add_subplot(1, 3, 1)
    if trace_example:
        rgb, mask, ev, trace, ann, dens = trace_example
        ev_img = 1 - np.minimum(np.abs(ev[1]), 1)
        panel = np.hstack([rgb.mean(-1), ev_img])
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
        ax.axvline(rgb.shape[1], color="#C44E52", lw=1)
        ax.set_title("(a) 灰度帧（左）与事件帧（右）", fontsize=12)
        ax.axis("off")

    ax = fig.add_subplot(1, 3, 2)
    if trace_example:
        rgb, mask, ev, trace, ann, dens = trace_example
        aucs = [auc_score(t, mask) for t in trace]
        ax.plot(range(1, len(aucs) + 1), aucs, "o-", color="#C44E52", label="脉冲累积显著图")
        ax.axhline(auc_score(ann, mask), ls="--", color="#4C72B0", label="帧率 ANN 模型")
        ax.fill_between([1, len(aucs)], 0.5, 1, color="gray", alpha=.08)
        ax.set_xlabel("事件步数"); ax.set_ylabel("AUC")
        ax.set_ylim(0.5, 1.02)
        ax.set_title("(b) 决策随事件的累积", fontsize=12)
        ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(alpha=.25)

    ax = fig.add_subplot(1, 3, 3)
    cmap = {"intensity": "#4C72B0", "color": "#55A868", "orientation": "#C44E52"}
    for cond in conds:
        sel = [r for r in records if r["cond"] == cond]
        ax.scatter([r["density"] for r in sel], [r["energy_ratio"] for r in sel],
                   s=30, color=cmap[cond],
                   label={"intensity": "亮度目标", "color": "颜色目标",
                          "orientation": "朝向目标"}[cond])
    ax.axhline(1.0, ls=":", color="gray")
    ax.set_xscale("log")
    ax.set_xlabel("事件密度（每帧）"); ax.set_ylabel("能耗比（脉冲 / 帧率）")
    ax.set_title("(c) 事件稀疏性决定能耗收益", fontsize=12)
    ax.legend(frameon=False, fontsize=10); ax.grid(alpha=.25, which="both")
    fig.tight_layout()
    savefig(fig, f"{FIG}/fig5_snn.png")

    return {"records": records,
            "trace_auc": [float(auc_score(t, trace_example[1])) for t in trace_example[3]]
            if trace_example else None}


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
        summary["snn"] = exp_snn(atoms, ang, kern)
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
