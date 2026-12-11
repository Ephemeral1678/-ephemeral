#!/usr/bin/env bash
set +e +u
cd /workspace/-ephemeral || exit 1

# 1) stop stale jobs
pkill -f 'run_formal\.sh' 2>/dev/null || true
pkill -f 'eval_pusht\.py' 2>/dev/null || true
sleep 2

# 2) prepare directory and environment
RUN="04_improvement/runs/pusht_four_group_50_fixed"
mkdir -p "$RUN"

export DATASET_DIR="$PWD/03_reproduction/data"
export TORCH_HOME="$PWD/.venv/torch-cache"
export WANDB_MODE=disabled
export SDL_VIDEODRIVER=dummy
export MPLBACKEND=Agg
export MUJOCO_PY_FORCE_CPU=1
export HYDRA_FULL_ERROR=1
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin:${LD_LIBRARY_PATH:-}"

# 3) run 50 seeds sequentially, skipping any that already finished
for seed in $(seq 99 148); do
    out="$RUN/seed_$seed"
    if [ -f "$out/result.json" ]; then
        echo "skip seed $seed (already done)"
        continue
    fi
    mkdir -p "$out"
    echo "start seed $seed"
    if .venv/dino_wm_uv/bin/python -u 04_improvement/scripts/eval_pusht.py \
        --seed "$seed" \
        --target "03_reproduction/runs/pusht_short_mpc_25/seed_$seed/plan_targets.pkl" \
        --output "$out" \
        --risk-checkpoint 04_improvement/checkpoints/risk_head/p90 \
        --risk-weight 0.0 \
        --risk-threshold 0.19349340498447418 \
        --groups original,risk_only,fixed_short,full \
        > "$out/stdout.log" 2>&1; then
        echo "done seed $seed"
    else
        echo "FAILED seed $seed"
    fi
done

echo "ALL DONE"
