# 报告

## 编译

必须使用 XeLaTeX：

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

或：

```bash
latexmk -xelatex main.tex
```

## 文件

- `main.tex`：报告正文（模板示例内容需替换成 DINO-WM + UA-CEM）。
- `references.bib`：参考文献。
- `neurips_2026.sty`：NeurIPS 2026 样式。
- `figures/`：只放最终选中的图；每张图在 `figures/README.md` 记录来源 run。
- `build/`：编译中间产物（gitignore）。

## 原始模板

原始模板完整备份在 `../07_archive/template_original/`，包括 `main.pdf` 样例和模板说明 `README.md`。
模板说明的原样副本也放在本目录的 `README_template.md`，方便随时查看。

## 报告结构对照评分

- 第 3 节 复现（30 分）：方法 + 实现细节 + 复现对照表。
- 第 4 节 改进（40 分）：动机（来自复现失败）+ 方法（公式/伪代码/图）+ 同设置对比 + 消融 + 失败分析。
- 第 5 节 结论：带数字的结论 + 局限 + 未来工作。
