"""Check frozen synthetic demonstrations through the evaluation step API, without CEM."""

import hashlib
import json
import os

import numpy as np

from eval_pusht import BUDGET, CHECK_INTERVAL, ROOT
from generate_pusht_hard import COUNT
from pusht_snapshot import MEAN, STD, load_snapshot, setup_simulator
from screen_pusht_hard import motion


def verify_steps(env, target, commands):
    if commands.shape != (1, BUDGET, 2) or not np.isfinite(commands).all():
        raise ValueError("Expected 25 finite 2D actions")
    env.workers[0].reset()
    obs, state = env.prepare([1], target["state_0"])
    goal = target["state_g"]
    initial_success = bool(env.eval_state(goal, state)["success"][0])
    start_match = all(np.array_equal(obs[k], v[:, 0]) for k, v in target["obs_0"].items())
    distance, angle = motion(state[0], goal[0])
    hits = []
    for step in range(1, BUDGET + 1):
        result = env.step(commands[:, step - 1])
        if step % CHECK_INTERVAL == 0:
            state = np.stack([info["state"] for info in result[-1]])
            if env.eval_state(goal, state)["success"][0]:
                hits.append(step)
    end_match = all(np.array_equal(result[0][0][k], v[0, 0]) for k, v in target["obs_g"].items())
    exact = np.array_equal(state, goal)
    passed = (not initial_success and start_match and end_match and exact
              and BUDGET in hits and distance >= 40 and angle >= 40)
    return dict(passed=bool(passed), initial_success=initial_success,
                start_obs_match=start_match, goal_obs_match=end_match, exact_goal=exact,
                first_success=hits[0] if hits else None, success_at_25=BUDGET in hits,
                distance=float(distance), angle_deg=float(angle))


def make_env():
    import gym
    return gym.make("pusht", with_velocity=True, with_target=True)


def main():
    folder = ROOT / "04_improvement/results/pusht_hard_v3"
    # Git can check out the same JSON with CRLF on Windows and LF on Linux.
    manifest = (folder / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
    tasks = json.loads(manifest)["tasks"]
    if len(tasks) != COUNT or len({t["seed"] for t in tasks}) != COUNT:
        raise ValueError("Expected 50 distinct task seeds")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    local = setup_simulator()
    from env.venv import SubprocVectorEnv

    if not local:
        from omegaconf import OmegaConf
        from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
        cfg = OmegaConf.load(ROOT / "03_reproduction/checkpoints/outputs/pusht/hydra.yaml")
        if not cfg.env.dataset.normalize_action or cfg.frameskip != 5:
            raise ValueError("Expected normalized actions and frameskip=5")
        np.testing.assert_array_equal(ACTION_MEAN.numpy(), MEAN)
        np.testing.assert_array_equal(ACTION_STD.numpy(), STD)
    env = SubprocVectorEnv([make_env])
    rows, starts = [], set()
    try:
        env.update_env([{"shape": "T"}])
        for task in tasks:
            raw = (ROOT / task["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != task["sha256"]:
                raise ValueError(f"Snapshot changed: {task['seed']}")
            target = load_snapshot(ROOT / task["path"])
            if target["hard_v3"]["seed"] != task["seed"]:
                raise ValueError("Seed mismatch")
            starts.add(tuple(target["state_0"][0]))
            actions = target["gt_actions"].reshape(1, BUDGET, 2)
            commands = actions * STD + MEAN
            rows.append(dict(seed=task["seed"], **verify_steps(env, target, commands)))
    finally:
        env.close()
    failed = [r["seed"] for r in rows if not r["passed"]]
    first = {str(t): sum(r["first_success"] == t for r in rows)
             for t in range(CHECK_INTERVAL, BUDGET + 1, CHECK_INTERVAL)}
    result = dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  unique_starts=len(starts), failed=failed, first_success=first, tasks=rows)
    (folder / ("reachability_local.json" if local else "reachability.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(f"不同起点 {len(starts)}/{COUNT}，严格验收 {COUNT-len(failed)}/{COUNT}，失败 {failed}")
    print("首次成功步数分布", first)
    for key in ("distance", "angle_deg"):
        print(key, "最小/中位/最大", np.round(np.percentile([r[key] for r in rows], [0, 50, 100]), 1))
    if failed or len(starts) != COUNT:
        raise SystemExit("Reachability check failed")


if __name__ == "__main__":
    main()
