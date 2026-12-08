#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD"
output="${1:?Pass a run directory}"
export DATASET_DIR="$root/03_reproduction/data" TORCH_HOME="$root/.venv/torch-cache"
export WANDB_MODE=disabled SDL_VIDEODRIVER=dummy MPLBACKEND=Agg MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
shift
if (( $# == 0 )); then
    set -- 99 103 125 126 144
fi
for seed in "$@"; do
    case_dir="$output/seed_$seed"
    mkdir -p "$case_dir"
    if [[ ! -f "$case_dir/result.json" ]]; then
        echo "START seed=$seed"
        .venv/dino_wm_uv/bin/python -u 04_improvement/scripts/eval_pusht.py             --seed "$seed" --target "03_reproduction/runs/pusht_short_mpc_25/seed_$seed/plan_targets.pkl"             --output "$case_dir" --groups original,fixed_short >> "$case_dir/stdout.log" 2>&1
    fi
    echo "DONE seed=$seed"
done
