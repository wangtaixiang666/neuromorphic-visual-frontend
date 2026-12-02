# 从 summary.json 生成报告用的表格（Markdown），避免手工誊抄出错
import json
import numpy as np

d = json.load(open("../results/summary.json", encoding="utf-8"))
L = []

# 表：编码统计
dd = d["dict"]
L.append("| 指标 | 稀疏编码（本文） | PCA 主成分 |")
L.append("| --- | --- | --- |")
L.append(f"| 峰度（均值） | {dd['sc']['kurtosis']:.1f} | {dd['pca']['kurtosis']:.1f} |")
L.append(f"| 有效系数比例 | {dd['sc']['active_frac']*100:.1f}% | {dd['pca']['active_frac']*100:.1f}% |")
L.append(f"| 生命周期稀疏度 | {dd['sc']['lifetime_sparsity']:.2f} | {dd['pca']['lifetime_sparsity']:.2f} |")
rc = np.array(d["recon_curve"])
for k, es, ep in rc:
    if k in (5, 10, 20, 40):
        L.append(f"| 重构误差（K={int(k)}） | {es:.3f} | {ep:.3f} |")
L.append("")

# 表：显著性
agg = d["saliency"]["agg"]
L.append("| 条件 | 模型 | AUC | NSS | 首次命中 | 前三次命中 |")
L.append("| --- | --- | --- | --- | --- | --- |")
name = {"classic": "Itti 基线", "sc": "稀疏编码", "full": "稀疏+环绕"}
order = [("intensity", "亮度"), ("color", "颜色"), ("orientation", "朝向"), ("all", "平均")]
for key, cn in order:
    for v in ["classic", "sc", "full"]:
        a = agg[f"{key}|{v}"]
        L.append(f"| {cn} | {name[v]} | {a['auc']:.3f}±{a['auc_std']:.3f} | {a['nss']:.2f} | "
                 f"{a['hit1']*100:.0f}% | {a['hit3']*100:.0f}% |")
L.append("")

# 表：脉冲
rec = d["snn"]["records"]
L.append("| 目标类型 | 事件密度 | 帧率模型 AUC | 脉冲模型 AUC | 能耗比 |")
L.append("| --- | --- | --- | --- | --- |")
for cond, cn in [("intensity", "亮度"), ("color", "颜色"), ("orientation", "朝向")]:
    for cs in [0.10, 0.16, 0.24]:
        sel = [r for r in rec if r["cond"] == cond and abs(r["contrast"] - cs) < 1e-6]
        L.append(f"| {cn} | {np.mean([r['density'] for r in sel])*100:.1f}% | "
                 f"{np.mean([r['auc_ann'] for r in sel]):.3f} | "
                 f"{np.mean([r['auc_snn'] for r in sel]):.3f} | "
                 f"{np.mean([r['energy_ratio'] for r in sel]):.3f} |")
L.append("")

txt = "\n".join(L)
open("../results/tables.md", "w", encoding="utf-8").write(txt)
print(txt)
