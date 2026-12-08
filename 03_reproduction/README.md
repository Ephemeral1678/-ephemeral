# 复现：DINO-WM

## 代码来源

- 官方仓库：`../02_external/dino_wm/`（只读）
- 上游 commit：`0a9492fa12044b852ae9e001cc74604b79c8bb0c`（见 `../02_external/UPSTREAM.md`）
- 本目录只放复现配置、入口脚本、数据和结果，不改官方代码。

## 平台

实际复现环境：

- CloudStudio **A10**（24GB 显存、28 vCPU、111GB 内存），Ubuntu 24.04。
- 仓库路径示例：`/workspace/-ephemeral`（按实际路径替换）。
- Python 3.9 虚拟环境：`.venv/dino_wm_uv`（uv 环境；后续命令固定使用该解释器）。

Windows 原生**不能直接运行**：仓库的 `env/__init__.py` 会 import `pointmaze` →
`gym.envs.mujoco` / `d4rl` → `mujoco_py`，而 `mujoco-py==2.1.2.14` 不支持 Windows。
Windows 上只用于编辑代码；运行需要 Linux（CloudStudio / WSL2 / 其他 GPU 服务器）。

## 环境

### 1. 系统依赖

```bash
sudo apt-get update
sudo apt-get install -y build-essential patchelf libglew-dev libosmesa6-dev \
  libgl1 libglfw3 wget unzip
```

### 2. MuJoCo 210

Push-T 本身使用 Pymunk，不需要 MuJoCo 仿真；但仓库的 `env/__init__.py`
会无条件 import `pointmaze`，进而要求 `mujoco_py` 可导入。因此即使只跑 Push-T，
也必须安装 MuJoCo 210。

```bash
mkdir -p ~/.mujoco && cd ~/.mujoco
wget -c https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz
tar -xzf mujoco210-linux-x86_64.tar.gz
```

在 `~/.zshrc`（或 `~/.bashrc`）中加入：

```bash
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin
export DATASET_DIR=/workspace/-ephemeral/03_reproduction/data
export TORCH_HOME=/workspace/-ephemeral/.venv/torch-cache
export WANDB_MODE=disabled
export SDL_VIDEODRIVER=dummy
export MPLBACKEND=Agg
export MUJOCO_PY_FORCE_CPU=1
```

`DATASET_DIR`、`TORCH_HOME` 中的仓库路径按实际位置替换。

### 3. Python 环境

本组实际使用已存在的 `.venv/dino_wm_uv`：

```bash
.venv/dino_wm_uv/bin/python --version
.venv/dino_wm_uv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

从零重建时，官方推荐路径是：

```bash
conda env create -f env/environment.yaml
conda activate dino_wm
```

若使用 conda 环境，把下文命令中的 `.venv/dino_wm_uv/bin/python` 换成
`python`（先 `conda activate dino_wm`）。CloudStudio 上实际使用 Python 3.9 的
uv 虚拟环境；依赖清单以 `env/environment.yaml` 的 pip 段为准。首次运行会通过
`torch.hub` 下载 DINOv2 权重到 `$TORCH_HOME`，需要外网。

## 数据与权重

数据与 checkpoint 来自官方 OSF 项目：
<https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28>

本项目实际使用：

- `pusht_noise.zip`（约 2.6GB）→ `03_reproduction/data/pusht_noise/`

  ```text
  pusht_noise/
  ├── train/   # states.pth, rel_actions.pth, seq_lengths.pkl, velocities.pth, obses/
  └── val/
  ```

- `outputs.zip`（约 909MB）→ `03_reproduction/checkpoints/outputs/pusht/`

解压：

```bash
cd 03_reproduction/data
unzip -q pusht_noise.zip

cd ../checkpoints
unzip -q outputs.zip
find outputs -maxdepth 2 | head
```

**必须改 checkpoint 里的数据路径**：`train.py` 保存 `hydra.yaml` 时使用了
`resolve=True`，所以 `env.dataset.data_path` 是作者机器上的绝对路径。改成当前
机器上的实际路径：

```bash
grep -n "data_path" 03_reproduction/checkpoints/outputs/pusht/hydra.yaml
sed -i "s|data_path: .*|data_path: $PWD/03_reproduction/data/pusht_noise|" \
  03_reproduction/checkpoints/outputs/pusht/hydra.yaml
grep -n "data_path" 03_reproduction/checkpoints/outputs/pusht/hydra.yaml
```

## 复现命令（官方 checkpoint，50 例）

```bash
cd /workspace/-ephemeral

export DATASET_DIR="$PWD/03_reproduction/data"
export TORCH_HOME="$PWD/.venv/torch-cache"
export WANDB_MODE=disabled SDL_VIDEODRIVER=dummy MPLBACKEND=Agg MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

.venv/dino_wm_uv/bin/python 03_reproduction/scripts/benchmark_pusht.py \
  --run-dir 03_reproduction/runs/20261205_pusht_released_50 \
  --released
```

- `--released`：released 协议，最多 75 个环境步（3 轮 MPC，每轮 5 个模型步 ×
  frameskip 5），成功即提前停止；seed 固定为 99–148，共 50 例。
- 去掉 `--released` 是另一种 **25 环境步短 MPC** 协议：5 轮，每轮只执行
  1 个模型步（5 个环境步）。表中 25 步指标取的是 released 运行的**第一轮**
  （一次 CEM 规划后执行 5 个模型步），两者不是同一协议，不要混用。
- 脚本可断点续跑：已存在 `case_*/result.json` 的案例会跳过；每完成一例更新
  `summary.json`。
- 50 例共约 103 分钟（A10，单进程串行；每例平均约 2 分钟，首例约 1.7 分钟）。
- 每例会起一个环境子进程；`n_evals=50` 的完整规划会起 50 个仿真进程，CPU
  核数不足会明显变慢。

## 结果

released 协议（≤75 环境步，50 个固定 seed 99–148）：

| 设置 | 论文 | 复现 | 差距 |
| --- | ---: | ---: | ---: |
| Push-T，released 协议 | 0.90 | 45/50 = **0.90** | 0.00 |
| Push-T，released 运行的第一轮（25 环境步；改进实验基线） | — | 44/50 = **0.88** | — |

- 25 / 50 / 75 步累计通过数：**44 / 45 / 45**；seed 125 在第 50 步通过。
- 明细表：[results/reproduction_table.csv](results/reproduction_table.csv)
- 原始逐例结果：[results/pusht_released_50/summary.json](results/pusht_released_50/summary.json)
- 首轮指标：[results/pusht_failure_analysis/pusht_25step_metrics.csv](results/pusht_failure_analysis/pusht_25step_metrics.csv)
- 失败案例分析：[results/pusht_failure_analysis/analysis.md](results/pusht_failure_analysis/analysis.md)

说明：论文不直接报告 25 环境步设置下的成功率；25 步数字取 released 运行的
第一轮（也是改进实验 original 组的基线），不能与论文的 released 协议直接对齐。
released 协议的 0.90 与论文 Table 1 的 Push-T 成功率一致。

## 训练基线（可选）

当前复现对照表使用官方 checkpoint，不从零训练。如需训练：

```bash
cd 02_external/dino_wm
python train.py --config-name train.yaml \
  env=pusht frameskip=5 num_hist=3 \
  ckpt_base_path=/abs/path/03_reproduction
```

训练输出在 `ckpt_base_path/outputs/<date>/<time>/`；随后用对应的 `model_name`
按官方 README 的 `plan.py` 命令规划。

## Run 约定

```text
runs/YYYYMMDD_pusht_<method>_seed<N>/
├── config.yaml      # 完整解析后的配置
├── command.txt      # 实际运行的命令
├── stdout.log       # 完整日志
├── metrics.json     # 成功率、规划时间等
└── commit.txt       # 上游 commit + 本仓库 commit
```

数据、checkpoint、`runs/` 不进入 git；汇总结果放 `results/`，报告图从
`results/` 复制到 `05_report/figures/`。
