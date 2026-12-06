"""Run 50 reproducible, independently resumable Push-T evaluations on Linux."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPRODUCTION = ROOT / "03_reproduction"
UPSTREAM = ROOT / "02_external/dino_wm"
CASE_COUNT = 50
FIRST_SEED = 99
SUCCESS_KEY = "final_eval/success_rate"


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_final_metrics(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    metrics = next((row for row in reversed(rows) if SUCCESS_KEY in row), {})
    if metrics.get(SUCCESS_KEY) not in (0, 1):
        raise ValueError(f"Missing or invalid single-task result in {path}")
    return metrics


def summarize(run, released=False):
    results = [json.loads(path.read_text()) for path in sorted(run.glob("case_*/result.json"))]
    successes = sum(result["success"] for result in results)
    summary = {
        "planned": CASE_COUNT,
        "completed": len(results),
        "successes": successes,
        "success_rate": successes / len(results) if results else None,
        "paper_success_rate": 0.90,
        "sampling": "released validation-set sampler, one target per seed 99–148",
        "planner": {"candidates": 300, "elites": 30, "optimization_steps": 30,
                    "horizon_model_steps": 5, "execute_model_steps": 1, "max_mpc_rounds": 5},
        "max_environment_steps": 25,
        "cases": results,
    }
    if released:
        successes_at_25 = sum(result["success_at_25"] for result in results)
        summary.update(successes_at_25=successes_at_25,
                       success_rate_at_25=successes_at_25 / len(results) if results else None,
                       successes_at_75=successes,
                       success_rate_at_75=summary["success_rate"], max_environment_steps=75)
        summary["planner"].update(execute_model_steps=5, max_mpc_rounds=3)
    save_json(run / "summary.json", summary)
    print(f"Completed {len(results)}/{CASE_COUNT}, successes {successes}", flush=True)


def evaluate(run, index, env, released=False):
    seed = FIRST_SEED + index
    case = run / f"case_{index + 1:02d}"
    attempt = case / f"attempt_{time.time_ns()}"
    attempt.mkdir(parents=True)
    command = [sys.executable, "-u", __file__, "--case", str(seed), str(attempt)]
    if released:
        command.append("--released")
    (attempt / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    start = time.monotonic()
    print(f"Starting case {index + 1}/{CASE_COUNT}, seed {seed}", flush=True)
    with (attempt / "stdout.log").open("wb") as log:
        subprocess.run(command, cwd=UPSTREAM, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    metrics = read_final_metrics(attempt / "logs.json")
    result = {
        "case": index + 1,
        "seed": seed,
        "success": int(metrics[SUCCESS_KEY]),
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "attempt": str(attempt.relative_to(run)),
        "metrics": metrics,
    }
    if released:
        rows = [json.loads(line) for line in (attempt / "logs.json").read_text().splitlines()]
        rounds = [row for row in rows if "mpc/success_rate" in row]
        if not rounds or [row["step"] for row in rounds] != list(range(1, len(rounds) + 1)) or len(rounds) > 3:
            raise ValueError(f"Invalid MPC rounds in {attempt}")
        result.update(success_at_25=int(rounds[0]["mpc/success_rate"]),
                      executed_steps=25 * len(rounds))
    save_json(case / "result.json", result)


def run_case(seed, attempt, released=False):
    sys.path.insert(0, str(UPSTREAM))
    import hydra
    import plan
    from omegaconf import OmegaConf

    checkpoints = REPRODUCTION / "checkpoints"
    training_config = OmegaConf.load(checkpoints / "outputs/pusht/hydra.yaml")
    if training_config.frameskip != 5:
        raise ValueError("The 25-step benchmark requires a Push-T checkpoint with frameskip=5")

    class RecedingHorizonWorkspace(plan.PlanWorkspace):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The released workspace sets the execution length to the goal horizon.
            self.planner.n_taken_actions = self.cfg_dict["planner"]["n_taken_actions"]

    with hydra.initialize_config_dir(version_base="1.2", config_dir=str(UPSTREAM / "conf")):
        cfg = hydra.compose(config_name="plan_pusht", overrides=[
            "model_name=pusht", f"ckpt_base_path={checkpoints}", f"seed={seed}",
            "n_evals=1", "n_plot_samples=1", "goal_source=dset", "goal_H=5",
            f"planner.n_taken_actions={5 if released else 1}",
            f"planner.max_iter={3 if released else 5}",
        ])
    OmegaConf.save(cfg, attempt / "config.yaml", resolve=True)
    os.chdir(attempt)
    options = plan.cfg_to_dict(cfg)
    options.update(saved_folder=str(attempt), wandb_logging=False)
    plan.PlanWorkspace = RecedingHorizonWorkspace
    plan.planning_main(options)


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--released", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(DATASET_DIR=str(REPRODUCTION / "data"), WANDB_MODE="disabled",
               SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg", MUJOCO_PY_FORCE_CPU="1",
               TORCH_HOME=str(ROOT / ".venv/torch-cache"), HYDRA_FULL_ERROR="1")
    mujoco = str(Path.home() / ".mujoco/mujoco210/bin")
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (mujoco, env.get("LD_LIBRARY_PATH"))))

    with (run / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An evaluation is already running in {run}")
        subprocess.run([sys.executable, "-c", "import torch; assert torch.cuda.is_available()"],
                       check=True, env=env)
        summary_path = run / "summary.json"
        if summary_path.exists():
            previous = json.loads(summary_path.read_text())
            if previous["max_environment_steps"] != (75 if args.released else 25):
                parser.error("The run directory already contains a different evaluation protocol")
        summarize(run, args.released)
        for index in range(CASE_COUNT):
            if (run / f"case_{index + 1:02d}" / "result.json").is_file():
                continue
            try:
                evaluate(run, index, env, args.released)
            except subprocess.CalledProcessError:
                print(f"Case {index + 1} stopped. See its latest attempt's stdout.log.", file=sys.stderr)
                raise
            summarize(run, args.released)


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "--case":
        run_case(int(sys.argv[2]), Path(sys.argv[3]), "--released" in sys.argv[4:])
    else:
        main()
