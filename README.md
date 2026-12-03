# 从稀疏编码到注视点：面向巡检节点的轻量视觉前端实现与评估

From Sparse Coding to Fixation: A Lightweight Vision Front-End for Inspection Nodes

《类脑计算》期末报告配套代码。整条链路在 CPU 上用 NumPy/SciPy 跑通，不含深度学习框架，也不需要 GPU：**稀疏字典学习 → 非经典感受野环绕调制 → 多通道显著性竞争 → 反馈与算力分配**，每一级都能单独复现，报告中的每个数字都能由本仓库重新生成。

## 报告

| 文件 | 说明 |
| --- | --- |
| `report/类脑计算期末报告.docx` | 正文终稿（15 页，含 4 图 4 表，附两段核心代码与测试输出） |
| `report/类脑计算期末报告.pdf` | 打印预览版 |
| `report/report.md` | 报告源文件（Markdown），由 `report/postprocess.py` 排版成 docx |

## 目录结构

```
code/
  common.py         合成图像（dead-leaves / pop-out 场景）、DoG 核、AUC 与 NSS、绘图风格
  sparse_coding.py  Olshausen-Field 字典学习（ZCA 白化 + ISTA）、编码、重构误差曲线
  surround.py       特征图卷积、横向 DoG 调制、群体统计、冗余抑制曲线
  saliency.py       多通道显著图（亮度 / 颜色 / 朝向 / 稀疏能量）、WTA + 返回抑制、粗扫定窗
  experiments.py    串接四组实验，输出图片与 results/summary.json
  fig1_arch.py      系统总体架构图
  make_tables.py    从 summary.json 生成报告表格
figures/            4 张结果图 + 1 张架构图（300 dpi）
results/            summary.json（全部数值的唯一来源）、atoms.npz（学到的字典）、tables.md
report/             报告正文、排版脚本、docx 与 pdf
data/               空目录：图像全部由程序合成，无需外部数据集
```

## 快速开始

```bash
pip install -r requirements.txt
cd code
python experiments.py            # 全流程，CPU 约 6 分钟
python experiments.py e2 e3      # 只跑指定环节（e1 字典 / e2 环绕 / e3 显著性 / e4 反馈）
python fig1_arch.py              # 架构图
```

首次运行会在线学习字典并写入 `results/atoms.npz`；之后自动复用缓存，需要重学就删掉该文件。随机种子固定，重跑结果一致。

重新生成报告：`pandoc report.md -o raw.docx` 后执行 `python postprocess.py raw.docx 类脑计算期末报告.docx`（排版逻辑：宋体小四、三线表、页脚页码、代码块等宽字体）。

## 关键结果

显著性检测（12 个场景 × 3 类 pop-out，均值）：

| 指标 | Itti 基线 | 稀疏编码 | 稀疏编码 + 环绕调制 |
| --- | --- | --- | --- |
| AUC | 0.932 | 0.947 | **0.974** |
| NSS | 3.46 | 3.72 | **4.41** |
| 首次注视命中率 | 47.2% | 69.4% | **94.4%** |
| 前三次命中率 | 58.3% | 88.9% | **100%** |

反馈与算力分配（36 幅场景，精算窗口占 9%，粗扫占 25%，总代价 34%）：

| 策略 | 目标落入窗口 | 首次命中 | 平均 AUC |
| --- | --- | --- | --- |
| 中心窗 | 17% | 58% | 0.951 |
| 随机窗 | 8% | 39% | 0.949 |
| 反馈窗 | **67%** | 42% | 0.958 |
| 整图精算（代价 100%） | 100% | 92% | 0.974 |

- **编码效率**：学到的 138 个原子朝向相干度均值 0.77，82.6% 的原子相干度大于 0.5；系数峰度 93.9（PCA 仅 5.4），生命周期稀疏度 0.95（PCA 0.53），有效系数只占 7.6%。
- **环绕调制**：5×5 DoG 核直流增益严格为 0（核和 0.0），峰值响应 0.21 周期/像素；调制后峰度 6.12→10.28、平均绝对相关 0.224→0.151，抑制比与邻域/中心响应比的 Spearman ρ=0.80。
- **反馈**：34% 的算力把目标被精算到的概率从 8% 提到 67%，显著图 AUC 几乎不变；但首次命中率降到 42%，原因是窗内重算把峰顶锐化。这个反常结果在报告中如实保留。

## 运行环境

Python 3.13 + NumPy / SciPy / Matplotlib（`requirements.txt`），纯 CPU；报告排版另需 `python-docx` 与 pandoc。代码注释统一用 `#`，无文档字符串。

## 说明

课程作业，欢迎参考与讨论；引用报告中的结论请注明出处。
