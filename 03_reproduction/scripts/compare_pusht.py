"""Compare two planners on the first four saved Push-T evaluation targets."""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from benchmark_pusht import FIRST_SEED, REPRODUCTION, ROOT, SUCCESS_KEY, UPSTREAM
from benchmark_pusht import read_final_metrics, save_json


def run_case(mode, seed, source, output):
    sys.path.insert(0, str(UPSTREAM))
    import hydra
    import numpy as np
    import plan
    from omegaconf import OmegaConf

    with source.open("rb") as file:
        target = pickle.load(file)

    class PairedWorkspace(plan.PlanWorkspace):
        def perform_planning(self):
            metrics = super().perform_planning()
            rounds = self.planner.iter
            save_json(Path("result.json"), {
                "seed": seed, "mode": mode, "target_verified": True,
                "success": int(metrics[SUCCESS_KEY]), "rounds": rounds,
                "executed_steps": rounds * self.planner.n_taken_actions * self.frameskip,
                "metrics": read_final_metrics(Path("logs.json")),
            })
            return metrics

        def dump_targets(self):
            super().dump_targets()
            for key in ("state_0", "state_g", "gt_actions"):
                np.testing.assert_array_equal(getattr(self, key), target[key], err_msg=key)
            for key in ("obs_0", "obs_g"):
                for channel, values in getattr(self, key).items():
                    np.testing.assert_array_equal(values, target[key][channel], err_msg=key)
            print("TARGET_MATCH", flush=True)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if mode == "shrinking":
                self.planner.n_taken_actions = 1
                cem = self.planner.sub_planner
                plan_actions = cem.plan

                def plan_remaining(*args, **kwargs):
                    cem.horizon = self.goal_H - self.planner.iter
                    print(f"PLANNING_WINDOW_MODEL_STEPS {cem.horizon}", flush=True)
                    return plan_actions(*args, **kwargs)

                cem.plan = plan_remaining

    shrinking = mode == "shrinking"
    checkpoint_root = REPRODUCTION / "checkpoints"
    model_cfg = OmegaConf.load(checkpoint_root / "outputs/pusht/hydra.yaml")
    if model_cfg.frameskip != 5:
        raise ValueError("Expected a Push-T checkpoint with frameskip=5")
    with hydra.initialize_config_dir(version_base="1.2", config_dir=str(UPSTREAM / "conf")):
        config = hydra.compose(config_name="plan_pusht", overrides=[
            "model_name=pusht", f"ckpt_base_path={checkpoint_root}", f"seed={seed}",
            "n_evals=1", "n_plot_samples=1", "goal_source=dset", "goal_H=5",
            f"planner.max_iter={5 if shrinking else 3}",
            f"planner.n_taken_actions={1 if shrinking else 5}",
        ])
    OmegaConf.save(config, output / "config.yaml", resolve=True)
    os.chdir(output)
    options = plan.cfg_to_dict(config)
    options.update(saved_folder=str(output), wandb_logging=False)
    plan.PlanWorkspace = PairedWorkspace
    plan.planning_main(options)


def compare(old, run):
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DATASET_DIR=str(REPRODUCTION / "data"), WANDB_MODE="disabled",
               SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg", MUJOCO_PY_FORCE_CPU="1",
               TORCH_HOME=str(ROOT / ".venv/torch-cache"))
    lib_path = str(Path.home() / ".mujoco/mujoco210/bin")
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (lib_path, env.get("LD_LIBRARY_PATH"))))
    results = []
    for index in range(4):
        old_case = old / f"case_{index + 1:02d}"
        original = json.loads((old_case / "result.json").read_text())
        source = old / original["attempt"] / "plan_targets.pkl"
        seed = FIRST_SEED + index
        if original["seed"] != seed:
            raise ValueError(f"Unexpected reference seed in {old_case}")
        for mode in ("released_capped", "shrinking"):
            output = run / f"seed_{seed}" / mode
            output.mkdir(parents=True, exist_ok=True)
            if not (output / "result.json").exists():
                print(f"START {seed} {mode}", flush=True)
                command = [sys.executable, "-u", __file__, "--case", mode, str(seed), str(source), str(output)]
                with (output / "stdout.log").open("ab") as log:
                    subprocess.run(command, cwd=UPSTREAM, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
            result = json.loads((output / "result.json").read_text())
            result["fixed_reference_success"] = original["success"]
            results.append(result)
            save_json(run / "comparison.json", results)
            print(f"DONE {seed} {mode}: {result['success']} in {result['executed_steps']} steps", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--case":
        run_case(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    else:
        compare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
