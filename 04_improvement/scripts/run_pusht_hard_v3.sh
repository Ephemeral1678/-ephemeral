#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=.venv/dino_wm_uv/bin/python
run=04_improvement/runs/pusht_hard_v3
targets=04_improvement/results/pusht_hard_v3/targets
export DATASET_DIR="$PWD/03_reproduction/data" TORCH_HOME="$PWD/.venv/torch-cache"
export WANDB_MODE=disabled SDL_VIDEODRIVER=dummy MPLBACKEND=Agg MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco210/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$py" -u 04_improvement/scripts/verify_pusht_hard.py
for seed in {40001..40050}; do
    echo "START seed=$seed"
    for weight in 0.5 0; do
        out="$run/seed_$seed/lambda_$weight"
        if [[ -s "$out/result.json" ]]; then continue; fi
        mkdir -p "$out"
        groups=full
        if [[ "$weight" == 0.5 ]]; then groups=original,risk_only,fixed_short,full; fi
        "$py" -u 04_improvement/scripts/eval_pusht.py \
            --seed "$seed" --target "$targets/seed_$seed.npz" --output "$out" \
            --risk-checkpoint 04_improvement/checkpoints/risk_head/p90 \
            --risk-weight "$weight" --risk-threshold 0.19349340498447418 \
            --groups "$groups" 2>&1 | tee -a "$out/stdout.log"
    done
    "$py" - "$run/seed_$seed" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
paired, trigger = [json.loads((root / f"lambda_{w}/result.json").read_text())
                   for w in ("0.5", "0")]
assert paired["target_verified"] and trigger["target_verified"]
assert paired["groups"]["original"]["first_plan_sha256"] == trigger["groups"]["full"]["first_plan_sha256"]
PY
    echo "DONE seed=$seed"
    if [[ "${1:-}" == --smoke ]]; then exit 0; fi
done
