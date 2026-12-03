# 从 summary.json 生成报告用的表格（Markdown），避免手工誊抄出错
import json
import numpy as np

d = json.load(open("../results/summary.json", encoding="utf-8"))
L = []

# 表 2：编码统计
dd = d["dict"]
rc = np.array(d["recon_curve"])
def err(k):
    row = rc[np.isclose(rc[:, 0], k)]
    return row[0, 1], row[0, 2]
e5, e10, e40 = err(5), err(10), err(40)
L.append("| 指标 | 稀疏编码（本文） | PCA 主成分 |")
L.append("| --- | --- | --- |")
L.append(f"| 峰度（均值） | {dd['sc']['kurtosis']:.1f} | {dd['pca']['kurtosis']:.1f} |")
L.append(f"| 有效系数比例 | {dd['sc']['active_frac']*100:.1f}% | {dd['pca']['active_frac']*100:.1f}% |")
L.append(f"| 生命周期稀疏度 | {dd['sc']['lifetime_sparsity']:.2f} | {dd['pca']['lifetime_sparsity']:.2f} |")
L.append(f"| 重构误差 K=5/10/40 | {e5[0]:.3f} / {e10[0]:.3f} / {e40[0]:.3f} | "
         f"{e5[1]:.3f} / {e10[1]:.3f} / {e40[1]:.3f} |")
L.append("")

# 表 3：显著性消融（只给平均列，分条件数值放正文）
agg = d["saliency"]["agg"]
L.append("| 模型 | 平均 AUC | NSS | 首次命中 | 前三次命中 |")
L.append("| --- | --- | --- | --- | --- |")
name = {"classic": "Itti 基线", "sc": "稀疏编码", "full": "稀疏+环绕"}
for v in ["classic", "sc", "full"]:
    a = agg[f"all|{v}"]
    L.append(f"| {name[v]} | {a['auc']:.3f} | {a['nss']:.2f} | "
             f"{a['hit1']*100:.0f}% | {a['hit3']*100:.0f}% |")
L.append("")

# 表 4：反馈与算力分配
fa = d["feedback"]["agg"]
L.append("| 策略 | 精算面积 | 目标落入窗口 | 首次命中 | 平均 AUC |")
L.append("| --- | --- | --- | --- | --- |")
for st, cn in [("center", "中心窗"), ("random", "随机窗"),
               ("feedback", "反馈窗"), ("full", "整图精算")]:
    a = fa[st]
    L.append(f"| {cn} | {a['cost']*100:.0f}% | {a['inside']*100:.0f}% | "
             f"{a['hit1']*100:.0f}% | {a['auc']:.3f} |")
L.append("")

txt = "\n".join(L)
open("../results/tables.md", "w", encoding="utf-8").write(txt)
print(txt)
