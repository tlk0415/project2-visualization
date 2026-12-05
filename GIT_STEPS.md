# 用 GitHub Desktop 建仓库并提交（分步清单）

目标：一个有 7 条提交、信息清晰的仓库，而不是一次性的「全部上传」。
全程只用 GitHub Desktop，不需要命令行。预计 10 分钟。

---

## 0. 把这个文件夹变成仓库

`project2-visualization` 文件夹已经存在，所以不要用 `New repository`（它会去新建目录），用「添加」的方式：

1. 打开 GitHub Desktop → `File` → `Add Local Repository…`
2. 选中 `C:\Users\talnk\Desktop\python程序设计\项目二\project2-visualization`
3. 它会问 *“does not appear to be a Git repository. Would you like to create a repository here instead?”* → 点 **create a repository**
4. 弹出创建窗口：
   - **Name**：`project2-visualization`（已自动填好）
   - **Description**：`Matplotlib visualisation of Iris classifiers — 深圳大学 Python 程序设计 小项目二`
   - **不勾** `Initialize this repository with a README`（我们已经有 README.md）
   - **不勾** `.gitignore`、不选 License（我们已经有 .gitignore）
5. 点 `Create repository`。

> 如果第 3 步没有出现询问、而是直接报「目录已存在」，走这条备用路线：
> ① 在资源管理器里把 `project2-visualization` 改名为 `project2-visualization-src`；
> ② `File` → `New repository…`，Name 填 `project2-visualization`，Local path 填 `项目二`，其余不勾，Create；
> ③ 把 `-src` 里的**全部内容**（包括 `.venv`）剪切进新目录，删掉 `-src`。
> `.venv` 移过去后如果 `Scripts\activate` 报错，删掉重建即可（README 里有三行命令）。

## 1. 确认 Changes 面板

建好后 `Changes` 面板会列出几十个文件，`.venv` 不会出现（`.gitignore` 已排除）。
如果 `.venv` 或 `__pycache__` 出现在列表里，说明 `.gitignore` 没生效——先检查

## 2. 七次提交

在 `Changes` 面板**左侧**勾选要提交的文件（可以按住 Shift 连续选、Ctrl 逐个选），在左下角 `Summary` 填提交信息，点 `Commit to main`。**每次只勾当次要提交的文件**，其余留到后面。

| # | 勾选的文件 | Summary（提交信息） |
|---|---|---|
| 1 | `main.py`、`requirements.txt`、`.gitignore`、`data/learning_history.csv`、`data/learning_states.npz`、`task-sources/Task-1.pdf`、`task-sources/Task-2.pdf`、`task-sources/Task-3.pdf`、`task-sources/Task-4.pdf` | `chore: 导入课程起始工程（流水线、数据、题目原文）` |
| 2 | `tasks.py` | `feat: 实现 Task 1-3 的四个绘图函数（区域、概率面板、3D 边界、3D 概率）` |
| 3 | `extension.py` | `feat(task4): 读取保存的 301 个状态，回放成 GIF 与准确率曲线` |
| 4 | `make_evidence.py`、`evidence/metrics.json` | `feat: 复算报告引用的全部数值并落盘为 metrics.json` |
| 5 | `outputs/` 下全部 9 个文件（8 张 png + `learning_replay.gif`） | `feat(outputs): 运行产物（8 张图 + 61 帧回放动画）` |
| 6 | `README.md`、`requirements.lock.txt` | `docs: README（结构、运行、实现要点、Task 4 说明、局限）` |
| 7 | `report/` 下全部文件 | `docs(report): 实验报告 LaTeX 源文件与拼版图` |

提交信息用中文没问题；如果你想让仓库看起来更「国际学生风格」，把每条换成英文即可，例如 `feat: implement the four plotting functions for tasks 1-3`。

## 3. 发布

1. 右上角 `Publish repository`
2. **取消勾选** `Keep this code private`
3. 点 `Publish repository`

发布后地址形如 `https://github.com/tlk0415/project2-visualization`。报告里已经用 `\url{...}`
写了这个地址（`main.tex` 的 Objectives 一节）；如果你的仓库名或用户名不同，改那一处即可。

## 4. 交作业前的自检

```bash
python main.py --completed
python extension.py --check
```

- 第 1 条不再出现 `NotImplementedError`，`outputs\` 里有 8 张 png 和 1 个 GIF（共 9 个）；
- 第 2 条三行都是 `True`；
- 仓库首页能看到 `README.md` 的图片；
- 助教点开链接**不需要登录**（浏览器无痕窗口试一次）。

## 常见问题

**Q：`Changes` 里文件太多，找不到某一个？**
用左上角搜索框过滤文件名。

**Q：我不小心把 `.venv` 提交了？**
删除 `.venv` 文件夹里的内容太重；更快的办法：`Repository` → `Repository settings` → 确认 `.gitignore` 已生效，然后 `git rm -r --cached .venv` 需要命令行。**建议**：提交前把 `.venv` 改名成 `.venv_bak`，让 GitHub Desktop 看不到它，提交完再改回来。

**Q：想少分几次提交可以吗？**
可以。最少分两次（「代码」一次、「产物与报告」一次）。分得细只是让助教看到实现顺序，不强制。

**Q：报告里的图是从哪里来的？**
`report/figs/` 里的图由 `outputs/` 的原始图裁白边后拼版得到，来源写在报告 `\caption` 里。重新生成：跑 `python main.py` 与 `python extension.py`。
