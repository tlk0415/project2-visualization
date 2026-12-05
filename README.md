# 项目二 · 分类器可视化（Matplotlib / Iris）

用 Matplotlib 把已经拟合好的分类器「画出来」：两类分类器在花瓣平面上的决策区域与概率场、三特征空间里的 0.5 决策平面与概率云，以及一次把 301 个训练状态逐帧回放的动画。

数据来自 `scikit-learn` 自带的 Iris（150 朵、3 个种），代码**只做可视化**，不重新设计模型——`main.py` 负责划分、标准化与拟合，`tasks.py` 只接受已拟合对象并作图。

![Task 1](outputs/logistic_regions.png)

## 目录结构

```
project2-visualization/
├── main.py                  # 给定流水线：分层划分、标准化、拟合、调用绘图（不改）
├── tasks.py                 # 四个必需绘图函数 + Task 4 的 draw_frame
├── extension.py             # Task 4：读取保存的 301 个状态，回放成 GIF / 曲线 / 对照图
├── make_evidence.py         # 复算报告里引用的每一个数字 → evidence/metrics.json
├── requirements.txt         # 依赖范围（安装用）
├── requirements.lock.txt    # 本机实测的精确版本（复现用）
├── data/
│   ├── learning_history.csv # 301 个 epoch 的训练/验证准确率
│   └── learning_states.npz  # weights (301,2,3) + biases (301,3)
├── outputs/                 # 运行产物（6 张核心图 + 3 个扩展产物，含 GIF，共 9 个）
├── evidence/metrics.json    # 报告引用的全部数值
├── task-sources/            # 题目原始 PDF（讲义页）
├── report/                  # LaTeX 报告（main.tex）、拼版图、make_figs.py、OVERLEAF.md
└── GIT_STEPS.md             # 用 GitHub Desktop 建仓库、分 7 次提交的清单
```

## 运行

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows；macOS/Linux 用 source .venv/bin/activate
python -m pip install -r requirements.txt

python main.py                    # 6 张核心图 → outputs/
python main.py --completed        # 同上，但若有未实现的绘图调用则非零退出
python extension.py               # Task 4：3 个产物
python extension.py --check       # 只校验状态与日志是否一致，不画图
python make_evidence.py           # 复算数字 → evidence/metrics.json
python report/make_figs.py        # 从 outputs/ 裁掉白边 → report/figs/
```

实测：`main.py` 约 2.6 s，`extension.py` 约 14.1 s（含 61 帧 GIF），`make_evidence.py` < 1 s。环境：Windows 11、Python 3.14.7、numpy 2.5.5、matplotlib 3.11.2、scikit-learn 1.9.1、Pillow 12.3.0。

## 四个任务与产物

| 任务 | 函数 | 产物 |
| --- | --- | --- |
| #1 比较分类器 | `plot_regions`、`plot_probabilities` | `logistic_regions.png`、`logistic_probabilities.png`、`forest_regions.png`、`forest_probabilities.png` |
| #2 3D 决策边界 | `plot_boundary_3d` | `boundary_3d.png` |
| #3 3D 概率视图 | `plot_probability_3d` | `probability_3d.png` |
| #4 扩展：状态回放 | `draw_frame` + `extension.py` | `learning_replay.gif`、`learning_accuracy.png`、`learning_frames.png` |

### 实现要点

- **离散区域**：先把 `region`（已是类别 ID）用 `BoundaryNorm` + `contourf` 填成三块浅色，再用 `contour(region, levels=[0.5,1.5])` 从**同一张标签网格**反推边界，因此边界与色块永远自洽，不需要模型方程。
- **概率面板**：三个面板共用 `levels=linspace(0,1,11)` 与 `vmin/vmax=0/1`，色标才可比；每个面板另画一条点线表示 argmax 边界，与 #1 的区域图位置一致。
- **3D 平面**：`w₄ > 0` 时平面很陡，在花瓣长全区间上会跑出花瓣宽的观测盒。函数只绘制**落在实测盒内**的那一条带（按每行 x₂ 反解 x₃ 的上下界），而不是整张平面。
- **概率列索引**：三分类的 virginica 是 `p[..., 2]`，二分类的 `classes_` 是 `[1, 2]`，virginica 是 `p[:, 1]`。两处都从 `model.classes_` 里查，不写死。
- **坐标空间**：所有图的横纵轴都是**原始厘米**。`main.py` 的网格本身是厘米，预测前才标准化；回放里的状态是在标准化空间拟合的，所以先按 `x·(W/σ) + (b − (μ/σ)·W)` 折算到厘米再用，这样动画与第 1 张图共用同一套坐标轴。
- **复用同一渲染器**：`plot_regions` 与 `draw_frame` 共享 `_region_map`，保证第 1 张图和动画的每一帧配色、图例、坐标完全一致。

## Task 4：为什么选「学习回放」

题目给了 `learning_states.npz`（301 个状态）和 `learning_history.csv`，这两份数据只服务于回放这一种扩展。它比「把 #2 和 #3 叠在一起」多做三件事：

1. 回答其它五张图回答不了的问题——**决策边界是怎么移动的**（第 0 帧三色混杂，第 15 帧 setosa 已分离，第 300 帧两团之间那条边界才稳定）；
2. 提供**可校验的证据**：用保存的 `(W, b)` 重算 epoch 0 / 15 / 300 的准确率，与日志**逐位一致**（26.7% / 70.5%·68.9% / 97.1%·91.1%），说明动画画的就是日志里的模型；
3. 给出一个反直觉结论：验证准确率**最高 95.6%（第 125 个 epoch）**，最后一行只有 91.1%——只看日志最后一行会选错模型。

重算方式：`scores = scaler.transform(X) @ W + b`，`argmax` 取类别；`W` 形状 `(2, 3)`，`b` 形状 `(3,)`，状态里的特征顺序是 `[花瓣长, 花瓣宽]`。状态本身是在标准化特征上拟合的，画图前用 `W/σ` 与 `b − (μ/σ)·W` 折算到厘米，`extension.py --check` 会验证折算前后打分逐位相同。

## 数据

Iris 随 `scikit-learn` 分发，无需下载：`sklearn.datasets.load_iris()`（150 行，4 个特征，3 个类，各 50 朵）。本项目的划分与 `main.py` 一致——`test_size=0.3`、`stratify=y`、`random_state=42`，得到 105 训练 / 45 验证；标准化器只用训练行拟合。四个原始特征依次为萼片长、萼片宽、花瓣长、花瓣宽（cm）。

## 复现性

- 版本：见 `requirements.lock.txt`；报告里的数字由 `make_evidence.py` 一次算出，不手抄讲义。
- 随机性：划分与随机森林都固定 `random_state=42`；`LogisticRegression` 默认 lbfgs，确定性。
- 校验：`python main.py --completed` 通过（0 个未实现调用）；`python extension.py --check` 三个检查点全部 `True`。

## 已知局限

- 二维视图只用了花瓣长/宽，丢掉了萼片两个特征：77 号与 106 号花在二维上几乎压在边界线上，而在四维里并不难分。
- 随机森林无法外推：网格上花瓣长 > 4.8 cm 的区域有 9.6% 被判成 setosa（实测 setosa 花瓣长最大只有 1.9 cm），逻辑回归此处为 0。
- 3D 平面只画盒内那一条带，读图时要记住「带外仍是同一张平面」。
- GIF 无法印刷，报告中以关键帧与准确率曲线代替。
