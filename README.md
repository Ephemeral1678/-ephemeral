# DINO-WM 复现与不确定性感知规划改进

单人课程设计项目。基于冻结 DINOv2 特征的 world model（DINO-WM），复现 Push-T 上的零样本规划，并在其基础上实现不确定性感知的 CEM 规划（UA-CEM）。

## 目录

| 目录 | 内容 |
|---|---|
| `00_course/` | 课程评分标准 |
| `01_topic/` | 选题指南、论文 PDF、论文笔记 |
| `02_external/` | 官方代码（只读，不修改） |
| `03_reproduction/` | 复现：配置、脚本、数据、checkpoint、runs、结果 |
| `04_improvement/` | 改进：UA-CEM 代码、配置、实验 |
| `05_report/` | LaTeX 报告、图、编译产物 |
| `07_archive/` | 原始模板备份、旧实验 |

## 快速开始

1. 官方仓库：`02_external/dino_wm/`（只读；commit 记录在 `02_external/UPSTREAM.md`）。
2. 环境与数据：按 `03_reproduction/README.md` 配置。
3. 复现实验：结果写入 `03_reproduction/runs/`，汇总到 `03_reproduction/results/`。
4. 改进实验：按 `04_improvement/README.md` 运行，结果写入 `04_improvement/runs/`。
5. 报告：在 `05_report/` 用 XeLaTeX 编译 `main.tex`。

## 实验约定

- 一个实验一个 run 文件夹：`runs/YYYYMMDD_<env>_<method>_seed<N>/`。
- 每个 run 至少保留：`config.yaml`、`command.txt`、`stdout.log`、`metrics.json`、`commit.txt`。
- 数据、权重、runs 不进入 git；报告图从 `results/` 复制到 `05_report/figures/`。

## 报告编译

必须使用 XeLaTeX：

```bash
cd 05_report
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```
#测试推送