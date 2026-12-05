# 报告编译说明（Overleaf）

本地没有装 TeX，这份报告在 Overleaf 上编译（与项目一相同流程）。

## 步骤

1. 新建 Overleaf 项目 → **Upload Project**，把本目录的 `main.tex` 和 `figs/` 一起上传
   （也可以把 `main.tex` 和 `figs/` 压成一个 zip 再上传，Overleaf 会自动解包）。
2. 左上角 **Menu → Compiler** 选 **XeLaTeX**（不是 pdfLaTeX）。
   模板用了 `xeCJK` 和 `fontspec`，pdfLaTeX 一定失败。
3. 编译。首次约 20–40 秒。

## 编译前唯一需要改的地方

封面的提交时间写的是 `2026.12.09`。按你实际提交的那天改：

```latex
\underline{\makebox[8cm][c]{2026.12.09}}}\\[1.5cm]
```

（在 `main.tex` 封面那一节，第 85 行附近）

## 字体

模板用 `Noto Serif CJK SC`，Overleaf 自带。若换到别的平台报缺字体，
`main.tex` 开头已经写了退化逻辑：找不到 `Noto Serif CJK SC` 就自动用
`Noto Serif SC`，再不行用 `FandolSong`。

## 页数：正文上限 8 页

当前正文预计 5 页左右（封面、批阅页各占 1 页，不算正文）。编译后如果超过 8 页，
按这个顺序删（从影响最小的开始）：

1. 删表 3（回放校验表），正文里"表 3"的引用改成文字描述；
2. 删 §3 里的两段 `verbatim` 代码（保留文字说明）；
3. 把 `\includegraphics[width=0.98\linewidth]` 的两张宽图降到 `0.85\linewidth`；
4. 把 `\captionsetup` 的 `font=small` 改成 `footnotesize`。

**不要**删「本人贡献」一节和 4 张任务图 —— 那是评分表里的必查项。

## 图是从哪来的

`figs/*.png` 由 `make_figs.py` 从 `../outputs/` 里的原图去掉白边生成。
如果重新跑了 `main.py` / `extension.py`，在项目根目录执行：

```bash
python report/make_figs.py
```

再重新上传 `figs/`。

## 交作业前核对

- [ ] 正文 ≤ 8 页
- [ ] 4 张任务图都在（图 1 双面板、图 2 三联、图 3 双面板、图 4 三帧）
- [ ] 「本人贡献」一节在
- [ ] 封面姓名、学号、班级、日期正确
- [ ] 代码仓库地址 `https://github.com/tlk0415/project2-visualization` 能匿名打开
