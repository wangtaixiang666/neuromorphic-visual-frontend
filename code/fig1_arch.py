# 生成报告用的系统总体架构图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "font.family": "sans-serif",
                     "axes.unicode_minus": False})

fig, ax = plt.subplots(figsize=(9.6, 4.0))
ax.set_xlim(0, 10.85); ax.set_ylim(0, 4.1); ax.axis("off")

blocks = [
    (0.15, "输入", "图像帧", "视网膜、LGN", "#EFEFEF"),
    (2.35, "① 稀疏编码", "过完备字典 ψ", "V1 简单细胞", "#DCE9F7"),
    (4.55, "② 环绕调制", "DoG 横向连接", "非经典感受野", "#DDEEDD"),
    (6.75, "③ 多通道竞争", "四通道 N(·)", "上丘、顶叶", "#FBE3D6"),
    (8.95, "④ 反馈", "窗口重算", "额顶反馈", "#EDE0F0"),
]
w, h, y = 1.75, 1.24, 2.30
for x, name, body, bio, col in blocks:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.045,rounding_size=0.09",
                                fc=col, ec="#666666", lw=1.0))
    ax.text(x + w / 2, y + h - 0.28, name, ha="center", va="center", fontsize=12.5,
            fontweight="bold", color="#222222")
    ax.text(x + w / 2, y + 0.40, body, ha="center", va="center", fontsize=10.5,
            color="#333333", linespacing=1.5)
    ax.text(x + w / 2, y - 0.26, bio, ha="center", va="center", fontsize=9.5,
            color="#8A5A32")

for i in range(len(blocks) - 1):
    x0 = blocks[i][0] + w
    ax.add_patch(FancyArrowPatch((x0 + 0.02, y + h / 2), (blocks[i + 1][0] - 0.03, y + h / 2),
                                 arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#444444"))

ax.text(5.4, 3.78, "前馈通路：感受野逐级变大，表征逐级抽象", ha="center", fontsize=10.5,
        color="#666666")

ax.add_patch(FancyArrowPatch((9.82, y - 0.46), (9.82, 1.36), arrowstyle="-", lw=1.1,
                             color="#9C6BAF", ls="--"))
ax.add_patch(FancyArrowPatch((9.82, 1.36), (5.42, 1.36), arrowstyle="-", lw=1.1,
                             color="#9C6BAF", ls="--"))
ax.add_patch(FancyArrowPatch((5.42, 1.36), (5.42, y - 0.46), arrowstyle="-|>", lw=1.1,
                             color="#9C6BAF", ls="--", mutation_scale=13))
ax.text(7.7, 1.04, "反馈：定位候选，只在该窗口内按全分辨率重算", ha="center", fontsize=10,
        color="#7B4C8F")

ax.text(0.15, 0.44, "输出：显著度图 + 注视序列 → 异常区域初筛、下游识别的输入门控",
        fontsize=10, color="#333333")
ax.text(0.15, 0.14, "评测：AUC / NSS / 命中率（选择性）  ·  精算面积占比（算力代价）",
        fontsize=9.5, color="#666666")

fig.tight_layout()
fig.savefig("../figures/fig1_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
print("saved")
