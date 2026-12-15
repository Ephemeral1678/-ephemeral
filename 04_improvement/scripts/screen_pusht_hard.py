"""Screen validation demonstrations without running CEM or reading planner outcomes."""

import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BUDGET = 25


def motion(start, goal):
    distance = np.linalg.norm(goal[..., 2:4] - start[..., 2:4], axis=-1)
    angle = np.abs((goal[..., 4] - start[..., 4] + np.pi) % (2 * np.pi) - np.pi)
    return distance, np.degrees(angle)


def screen(states, lengths, classic_starts):
    excluded, matched, candidates = [], set(), []
    for episode, length in enumerate(lengths):
        frames = states[episode, :int(length), :5]
        hits = {i for i, start in enumerate(classic_starts)
                if np.any(np.all(frames == start[:5], axis=1))}
        if hits:
            excluded.append(episode)
            matched.update(hits)
            continue
        distance, angle = motion(frames[:-BUDGET], frames[BUDGET:])
        for offset in np.flatnonzero((distance >= 20) & (angle >= 20)):
            d, a = float(distance[offset]), float(angle[offset])
            candidates.append(dict(episode=episode, offset=int(offset), distance=d,
                                   angle_deg=a, score=min(d / 20, a / 20)))
    if len(matched) != len(classic_starts):
        raise ValueError(f"Only matched {len(matched)}/{len(classic_starts)} classic starts")
    candidates.sort(key=lambda row: (-row["score"], row["episode"], row["offset"]))
    return excluded, candidates


def main():
    import torch

    data = ROOT / "03_reproduction/data/pusht_noise/val"
    classic = ROOT / "03_reproduction/runs/pusht_short_mpc_25"
    states = torch.load(data / "states.pth", map_location="cpu").float().numpy()
    with (data / "seq_lengths.pkl").open("rb") as file:
        lengths = pickle.load(file)
    starts, goals = [], []
    for seed in range(99, 149):
        with (classic / f"seed_{seed}/plan_targets.pkl").open("rb") as file:
            task = pickle.load(file)
        starts.append(task["state_0"][0])
        goals.append(task["state_g"][0])
    excluded, candidates = screen(states, lengths, starts)
    distance, angle = motion(np.asarray(starts), np.asarray(goals))
    count = len({row["episode"] for row in candidates})
    report = dict(split="val", budget=BUDGET, total_episodes=len(lengths),
                  excluded_episodes=excluded, eligible_episodes=count,
                  classic_joint_count=int(((distance >= 20) & (angle >= 20)).sum()),
                  candidates=candidates)
    out = ROOT / "04_improvement/runs/pusht_hard_v1/screen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"验证轨迹 {len(lengths)}，排除经典轨迹 {len(excluded)}，经典起点匹配 50/50")
    print(f"经典目标满足双条件 {report['classic_joint_count']}/50")
    print(f"候选窗口 {len(candidates)}，独立候选轨迹 {count}，回放前最多可选 {min(count, 20)}/20")
    print(out)


if __name__ == "__main__":
    main()
