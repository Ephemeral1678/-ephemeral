# 课程设计报告模板（中文 · NeurIPS 格式）

深圳大学课程设计报告的 LaTeX 模板：NeurIPS 2026 官方模板（preprint 模式）+ 中文支持。
`main.tex` 每个章节都写了“应该写什么、怎么写”，并附了图、表、公式、伪代码、
参考文献的完整示例；替换示例内容即可成文。

## 文件清单

| 文件 | 说明 |
|---|---|
| `main.tex` | 报告正文模板（含详细的中文写作指导注释） |
| `references.bib` | 示例参考文献（5 条已核对过的条目，请替换成你们自己的） |
| `neurips_2026.sty` | NeurIPS 2026 官方样式文件（随模板附带，不用另外下载） |
| `main.pdf` | 模板编译出来的样子，先看它再动手写 |

## 编译方法

**必须用 XeLaTeX**（pdfLaTeX 编不出中文）。

- **Overleaf（推荐）**：把本文件夹的全部文件一起上传为一个项目 →
  右上角 Menu → Compiler 选 `XeLaTeX` → Recompile。
  改了参考文献后要点两次 Recompile（或等 Overleaf 自动跑完）。
- **本地**：`latexmk -xelatex main.tex`，或依次运行
  `xelatex main.tex` → `bibtex main` → `xelatex main.tex` → `xelatex main.tex`。

## 报告结构（对应评分）

| 章节 | 内容 | 对应评分 |
|---|---|---|
| 摘要 | 200 字左右：背景、方法、关键数字、结论 | 报告部分 |
| 1 引言 | 背景 → 问题 → 锚点论文 → 你的工作 → 贡献列表 | 报告部分 |
| 2 相关工作 | 按主题分节 + 一张方法对比表 | 报告部分 |
| 3 复现工作 | 方法概述（框架图+公式）→ 实现细节（超参数表）→ 复现结果表（与原文并排） | 复现 30 分 |
| 4 改进设计 | 动机（来自复现中的观察）→ 方法（伪代码）→ 实验设置 → 主结果表 + 消融实验表 + 失败分析 | 改进 40 分 |
| 5 结论与展望 | 结论（带数字）+ 局限性 + 未来工作 | 报告部分 |
| 参考文献 / 附录 | BibTeX 管理；附录不计页数，正文须能独立成立 | 报告部分 |

篇幅建议：正文 6–8 页（不含参考文献和附录）。

## 关于 NeurIPS 2027

截至 2026 年 12 月，NeurIPS 2027 的官方模板尚未发布。本模板使用官方
NeurIPS 2026 作者包里的 `neurips_2026.sty`。2027 版发布后，只需把
`neurips_2027.sty` 放到同一文件夹，并把 `main.tex` 里的
`\usepackage[preprint]{neurips_2026}` 改成 `\usepackage[preprint]{neurips_2027}`，
其余内容不用动。

## 常见问题

- **中文显示为乱码 / 编译报错**：检查编译器是不是 XeLaTeX；确认用的是
  `main.tex`（不要用 Word 打开再保存，会破坏编码）。
- **报 `Font "Noto Serif CJK SC" not found`**：把 `main.tex` 里三行
  `\setCJKmainfont` 等改成注释里写的 Fandol 字体（TeX Live 自带）。
- **引用显示为 `[?]`、参考文献列表为空**：只跑了一次 xelatex。按上面的顺序
  跑完 `xelatex → bibtex → xelatex → xelatex`，或用 `latexmk -xelatex`。
- **图、表编号错乱**：`\label` 必须放在 `\caption` 之后；删掉 `.aux` 文件
  重新编译一次。
- **图表跑到奇怪的位置**：不要用 `[h]` 或 `[H]` 强行固定；用 `[t]` 让 LaTeX
  自己排版，图表总会出现在引用处附近。
