"""Screen validation demonstrations without running CEM or reading planner outcomes."""

import argparse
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


def screen(states, lengths, classic_starts, *, disjoint_windows=False):
    excluded, matched, candidates = [], set(), []
    for episode, length in enumerate(lengths):
        frames = states[episode, :int(length), :5]
        hits = set()
        blocked = np.zeros(max(0, len(frames) - BUDGET), dtype=bool)
        for i, start in enumerate(classic_starts):
            for t in np.flatnonzero(np.all(frames == start[:5], axis=1)):
                if disjoint_windows and t >= len(blocked):
                    continue
                hits.add(i)
                # Both endpoints count: [t, t+25] contains 26 frames.
                blocked[max(0, t - BUDGET):t + BUDGET + 1] = True
        if hits:
            excluded.append(episode)
            matched.update(hits)
            if not disjoint_windows:
                continue
        distance, angle = motion(frames[:-BUDGET], frames[BUDGET:])
        for offset in np.flatnonzero((distance >= 20) & (angle >= 20) & ~blocked):
            d, a = float(distance[offset]), float(angle[offset])
            candidates.append(dict(episode=episode, offset=int(offset), distance=d,
                                   angle_deg=a, score=min(d / 20, a / 20)))
    if len(matched) != len(classic_starts):
        raise ValueError(f"Only matched {len(matched)}/{len(classic_starts)} classic starts")
    candidates.sort(key=lambda row: (-row["score"], row["episode"], row["offset"]))
    return excluded, candidates


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--disjoint-windows", action="store_true",
                        help="v2: exclude overlapping frames instead of whole episodes")
    v2 = parser.parse_args().disjoint_windows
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
    excluded, candidates = screen(states, lengths, starts, disjoint_windows=v2)
    distance, angle = motion(np.asarray(starts), np.asarray(goals))
    count = len({row["episode"] for row in candidates})
    report = dict(split="val", budget=BUDGET, total_episodes=len(lengths),
                  excluded_episodes=excluded, eligible_episodes=count,
                  classic_joint_count=int(((distance >= 20) & (angle >= 20)).sum()),
                  candidates=candidates)
    if v2:
        report["classic_episodes"] = report.pop("excluded_episodes")
        report["protocol"] = "v2_disjoint_frames_one_per_episode"
    version = "v2" if v2 else "v1"
    out = ROOT / f"04_improvement/runs/pusht_hard_{version}/screen.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{version} 验证轨迹 {len(lengths)}，经典任务涉及 {len(excluded)} 条，经典起点匹配 50/50")
    print(f"经典目标满足双条件 {report['classic_joint_count']}/50")
    print(f"候选窗口 {len(candidates)}，涉及轨迹 {count}，每条取一例最多 {min(count, 20)}/20")
    print(out)


if __name__ == "__main__":
    main()
