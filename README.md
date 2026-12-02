# 从稀疏编码到脉冲注意：面向边缘设备的类脑视觉前端设计

From Sparse Coding to Spiking Attention: A Neuromorphic Vision Front-End for Edge Devices

《类脑计算》期末报告配套代码。整条链路在 CPU 上用 NumPy/SciPy 跑通，不含深度学习框架，也不需要 GPU：**稀疏字典学习 → 非经典感受野环绕调制 → 多通道显著性竞争 → 两层 LIF 脉冲实现**，每一级都能单独复现，报告中的每个数字都能由本仓库重新生成。

## 报告

| 文件 | 说明 |
| --- | --- |
| `report/类脑计算期末报告.docx` | 正文终稿（13 页，含 5 图 4 表） |
| `report/类脑计算期末报告.pdf` | 打印预览版 |
| `report/从稀疏编码到脉冲注意：面向边缘设备的类脑视觉前端设计.docx` | 同内容、个人信息留空的版本 |
| `report/report.md` | 报告源文件（Markdown），由 `report/postprocess.py` 排版成 docx |

## 目录结构

```
code/
  common.py         合成图像（dead-leaves / pop-out 场景）、DoG 核、AUC 与 NSS、绘图风格
  sparse_coding.py  Olshausen-Field 字典学习（ZCA 白化 + ISTA）、编码、重构误差曲线
  surround.py       特征图卷积、横向 DoG 调制、群体统计、冗余抑制曲线
  saliency.py       多通道显著图（亮度 / 颜色 / 朝向 / 稀疏能量）、WTA + 返回抑制
  snn.py            DVS 事件流模拟、两层 LIF、突触事件与能耗核算
  experiments.py    串接四组实验，输出图片与 results/summary.json
  fig1_arch.py      系统总体架构图
  make_tables.py    从 summary.json 生成报告表格
figures/            5 张结果图（300 dpi）
results/            summary.json（全部数值的唯一来源）、atoms.npz（学到的字典）、tables.md
report/             报告正文、排版脚本、docx 与 pdf
data/               空目录：图像全部由程序合成，无需外部数据集
```

## 快速开始

```bash
pip install -r requirements.txt
cd code
python experiments.py            # 全流程，CPU 约 6 分钟
python experiments.py e2 e3      # 只跑指定环节（e1 字典 / e2 环绕 / e3 显著性 / e4 脉冲）
python fig1_arch.py              # 架构图
```

首次运行会在线学习字典并写入 `results/atoms.npz`；之后自动复用缓存，需要重学就删掉该文件。随机种子全部固定（图像合成、块采样、事件流），重跑结果逐位一致。

重新生成报告：`pandoc report.md` 转 docx 后执行 `python postprocess.py raw.docx 类脑计算期末报告.docx`（排版逻辑：宋体小四 1.5 倍行距、三线表、页脚页码、标题冒号断行）。

## 关键结果

显著性检测（12 个场景 × 3 类 pop-out，均值）：

| 指标 | Itti 基线 | 稀疏编码 | 稀疏编码 + 环绕调制 |
| --- | --- | --- | --- |
| AUC | 0.932 | 0.947 | **0.974** |
| NSS | 3.46 | 3.72 | **4.41** |
| 首次注视命中率 | 47.2% | 69.4% | **94.4%** |
| 前三次命中率 | 58.3% | 88.9% | **100%** |

- **编码效率**：学到的 138 个原子朝向相干度均值 0.77，83% 的原子相干度大于 0.5；系数峰度 93.9（PCA 仅 5.4），生命周期稀疏度 0.95（PCA 0.53），有效系数只占 7.6%。
- **重构**：同等系数预算下 K=20 时相对误差 0.053，PCA 为 0.094；K 继续增大后 PCA 反超，说明过完备码的优势集中在稀疏端。
- **环绕调制**：5×5 DoG 核直流增益严格为 0（核和 0.0），峰值响应 0.21 周期/像素；调制后峰度 6.12→10.28、平均绝对相关 0.224→0.151，抑制比与邻域/中心响应比的 Spearman ρ=0.80。
- **脉冲实现**：事件密度 0.15%–14.9% 时，能耗为逐帧卷积的 0.8%–79%；累积显著图 4 步内 AUC 从 0.66 升到 0.995。颜色目标在事件通路中失效、高事件密度下收益收窄，这两处失败在报告中如实保留。

## 运行环境

Python 3.13 + NumPy / SciPy / Matplotlib（`requirements.txt`），纯 CPU；报告排版另需 `python-docx` 与 pandoc。代码注释统一用 `#`，无文档字符串。

## 说明

课程作业，欢迎参考与讨论；引用报告中的结论请注明出处。
