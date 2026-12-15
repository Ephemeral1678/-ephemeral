"""Freeze 50 synthetic Push-T tasks without running a planner."""

import hashlib
import json
import os
import subprocess

import numpy as np

from screen_pusht_hard import BUDGET, ROOT, motion

from pusht_snapshot import MEAN, STD, setup_simulator

COUNT = 50
LIMIT = 1000


def proposal(seed):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    block = rng.uniform(184, 328, 2)
    side = rng.choice([-1, 1])
    # Start above the crossbar in block coordinates, away from the centre line.
    agent = block + rotation @ [side * rng.uniform(25, 52), -rng.uniform(35, 75)]
    start = np.array([*agent, *block, angle, 0, 0], dtype=np.float32)
    heading = np.linspace(rng.uniform(-0.16, 0.16), rng.uniform(-0.85, 0.85), BUDGET)
    direction = np.column_stack((np.sin(heading), np.cos(heading)))
    commands = rng.uniform(0.14, 0.23) * direction @ rotation.T
    return start, commands.astype(np.float32)


def eligible(states):
    distance, angle = motion(states[0], states[-1])
    if not np.isfinite(states).all() or distance < 40 or angle < 40:
        return False
    # Exclude clipped pusher paths and blocks outside the play area.
    if np.any((states[:, :2] < 22) | (states[:, :2] > 490)):
        return False
    corners = np.array([[-60, 0], [60, 0], [-60, 30], [60, 30],
                        [-15, 120], [15, 120]])
    c, s = np.cos(states[:, 4:5]), np.sin(states[:, 4:5])
    x = states[:, 2:3] + c * corners[:, 0] - s * corners[:, 1]
    y = states[:, 3:4] + s * corners[:, 0] + c * corners[:, 1]
    return bool(((x >= 7) & (x <= 499) & (y >= 7) & (y <= 499)).all())


def main():
    base = ROOT / "04_improvement"
    run = base / "results/pusht_hard_v3"
    manifest = base / "results/pusht_hard_v3/manifest.json"
    if manifest.exists():
        raise FileExistsError(f"Already locked: {manifest}")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    setup_simulator()
    from env.pusht.pusht_wrapper import PushTWrapper
    env = PushTWrapper(with_velocity=True, with_target=True)
    tasks, starts = [], set()
    try:
        for attempt in range(1, LIMIT + 1):
            source = 30000 + attempt
            start, commands = proposal(source)
            if tuple(start) in starts:
                continue
            actions = (commands - MEAN) / STD
            commands = actions * STD + MEAN
            obs, states = env.rollout(1, start.copy(), commands)
            if not eligible(states) or env.eval_state(states[-1], start)["success"]:
                continue
            other, repeated = env.rollout(1, start.copy(), commands)
            if not np.array_equal(states, repeated) or any(
                    not np.array_equal(obs[k], other[k]) for k in obs):
                continue
            distance, angle = motion(states[0], states[-1])
            seed = 40001 + len(tasks)
            info = dict(seed=seed, source_seed=source, distance=float(distance),
                        angle_deg=float(angle), start=start.tolist(), goal=states[-1].tolist())
            path = run / f"targets/seed_{seed}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, seed=seed, state_0=start[None], state_g=states[-1:],
                                visual=obs["visual"][[0, -1]], proprio=obs["proprio"][[0, -1]],
                                gt_actions=actions.reshape(1, 5, -1))
            raw = path.read_bytes()
            tasks.append(dict(**info, path=path.relative_to(ROOT).as_posix(),
                              sha256=hashlib.sha256(raw).hexdigest()))
            starts.add(tuple(start))
            print(f"通过 {len(tasks)}/{COUNT} 尝试 {attempt} seed={seed} "
                  f"位移={distance:.1f} 旋转={angle:.1f}°", flush=True)
            if len(tasks) == COUNT:
                break
    finally:
        env.close()
    if len(tasks) != COUNT:
        raise RuntimeError(f"Only {len(tasks)}/{COUNT} after {LIMIT} attempts; no manifest locked")
    report = dict(protocol="synthetic_off_center_push_v3", budget=BUDGET, frameskip=5,
                  eval_seed=1, min_distance=40, min_angle_deg=40, attempts=attempt,
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(), tasks=tasks)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as file:
        json.dump(report, file, indent=2)
    print(f"已锁定 {COUNT} 例合成任务，清单 {manifest}")


if __name__ == "__main__":
    main()
