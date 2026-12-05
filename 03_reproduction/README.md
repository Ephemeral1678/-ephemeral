# 复现：DINO-WM

## 代码来源

- 官方仓库：`../02_external/dino_wm/`（只读）
- 上游 commit：`0a9492fa12044b852ae9e001cc74604b79c8bb0c`（见 `../02_external/UPSTREAM.md`）
- 本目录只放复现配置、入口脚本、数据和结果，不改官方代码。

## 平台

官方仓库面向 **Linux + Mujoco210**。Windows 本地建议用 WSL2 或 Docker；如果有老师提供的 Linux GPU 环境，直接在那边跑最省事。

## 环境

`env/environment.yaml` 是从官方仓库复制的环境文件：

```bash
conda env create -f env/environment.yaml
conda activate dino_wm
```

还需要安装 Mujoco210，并按官方 README 设置 `LD_LIBRARY_PATH`。完整步骤见 `../02_external/dino_wm/README.md`。

## 数据

数据与预训练 checkpoint 都在官方 OSF 链接：
<https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28>

数据集解压后设置：

```bash
export DATASET_DIR=/path/to/data
```

目录应包含：

```
data
├── pusht_noise/
├── point_maze/
└── wall_single/
```

先只做 **Push-T**，把 `pusht_noise` 下载好即可；时间允许再加 Point Maze / Wall。

## 快速基线：直接用官方 checkpoint

这是最快拿到复现数字的路径：

1. 下载官方 `checkpoints`，放到 `03_reproduction/checkpoints/`，保证结构为
   `checkpoints/outputs/pusht/`。
2. 在官方仓库目录下运行（把路径换成绝对路径）：

```bash
python plan.py --config-name plan_pusht.yaml \
  model_name=pusht \
  ckpt_base_path=/abs/path/03_reproduction/checkpoints \
  hydra.run.dir=/abs/path/03_reproduction/runs/20261204_pusht_official-ckpt
```

规划日志和可视化默认写到 Hydra 的 run dir，按上面的 `hydra.run.dir` 就会落到 `03_reproduction/runs/`。

## 训练基线

```bash
python train.py --config-name train.yaml \
  env=pusht frameskip=5 num_hist=3 \
  ckpt_base_path=/abs/path/03_reproduction
```

训练输出在 `ckpt_base_path/outputs/<date>/<time>/`；随后用对应的 `model_name` 规划：

```bash
python plan.py model_name=<model_name> \
  n_evals=5 planner=cem goal_H=5 goal_source='random_state' planner.opt_steps=30 \
  ckpt_base_path=/abs/path/03_reproduction \
  hydra.run.dir=/abs/path/03_reproduction/runs/<run_name>
```

具体参数以 `../02_external/dino_wm/README.md` 和 `conf/` 为准。

## Run 约定

```
runs/YYYYMMDD_pusht_<method>_seed<N>/
├── config.yaml      # 完整解析后的配置
├── command.txt      # 实际运行的命令
├── stdout.log       # 完整日志
├── metrics.json     # 成功率、规划时间等
└── commit.txt       # 上游 commit + 本仓库 commit
```

## 复现结果

汇总到 `results/reproduction_table.csv`：

| 任务 | 论文成功率 | 复现成功率（3 seeds） | 差距 | 备注 |
|---|---|---|---|---|
| Push-T | 从论文 PDF 核对 | 待填 | 待算 | 数据量/种子/评估协议 |

只做 Push-T 时，在报告中写明“已注明的子集设置”。
