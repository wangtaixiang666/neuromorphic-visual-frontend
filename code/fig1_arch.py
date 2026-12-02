# 生成报告用的系统总体架构图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "font.family": "sans-serif",
                     "axes.unicode_minus": False})

fig, ax = plt.subplots(figsize=(9.6, 4.3))
ax.set_xlim(0, 10.2); ax.set_ylim(0, 4.4); ax.axis("off")

blocks = [
    (0.15, "输入", "图像 / 事件流", "视网膜、LGN", "#EFEFEF"),
    (2.05, "① 稀疏编码", "过完备字典 ψ", "V1 简单细胞", "#DCE9F7"),
    (3.95, "② 环绕调制", "DoG 横向连接", "非经典感受野", "#DDEEDD"),
    (5.85, "③ 多通道竞争", "四通道 N(·) 归一化", "上丘、顶叶", "#FBE3D6"),
    (7.75, "④ 注意转移", "WTA + 返回抑制", "FEF、丘脑", "#EDE0F0"),
]
w, h, y = 1.75, 1.30, 2.35
for x, name, body, bio, col in blocks:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.045,rounding_size=0.09",
                                fc=col, ec="#666666", lw=1.0))
    ax.text(x + w / 2, y + h - 0.30, name, ha="center", va="center", fontsize=12.5,
            fontweight="bold", color="#222222")
    ax.text(x + w / 2, y + 0.42, body, ha="center", va="center", fontsize=10.5,
            color="#333333", linespacing=1.5)
    ax.text(x + w / 2, y - 0.28, bio, ha="center", va="center", fontsize=9.5,
            color="#8A5A32")

for i in range(len(blocks) - 1):
    x0 = blocks[i][0] + w
    ax.add_patch(FancyArrowPatch((x0 + 0.02, y + h / 2), (blocks[i + 1][0] - 0.03, y + h / 2),
                                 arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#444444"))

ax.text(5.1, 4.02, "前馈通路：感受野逐级变大，表征逐级抽象", ha="center", fontsize=10.5,
        color="#666666")

ax.add_patch(FancyArrowPatch((8.6, y - 0.50), (8.6, 1.42), arrowstyle="-", lw=1.1,
                             color="#9C6BAF", ls="--"))
ax.add_patch(FancyArrowPatch((8.6, 1.42), (4.85, 1.42), arrowstyle="-", lw=1.1,
                             color="#9C6BAF", ls="--"))
ax.add_patch(FancyArrowPatch((4.85, 1.42), (4.85, y - 0.50), arrowstyle="-|>", lw=1.1,
                             color="#9C6BAF", ls="--", mutation_scale=13))
ax.text(6.7, 1.10, "反馈 / 增益调节", ha="center", fontsize=10, color="#7B4C8F")

ax.text(0.15, 0.45, "输出：显著度图 + 注视序列 → 目标初筛、异常告警、下游识别的输入门控",
        fontsize=10, color="#333333")
ax.text(0.15, 0.15, "评测：AUC / NSS / 命中率（选择性）  ·  突触事件数 / 等效能耗（硬件代价）",
        fontsize=9.5, color="#666666")

fig.tight_layout()
fig.savefig("../figures/fig1_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
print("saved")
