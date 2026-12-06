"""Collect positive goal-cost errors for CEM action prefixes in one Push-T episode."""

import argparse
import hashlib
from math import isqrt
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_improvement/src"))
sys.path.insert(0, str(ROOT / "03_reproduction/scripts"))
from benchmark_pusht import UPSTREAM, run_case, save_json
from risk_samples import candidate_ranks, episode_partition, prefix_examples


def collect(episode, output, iterations):
    sys.path.insert(0, str(UPSTREAM))
    import hydra
    import numpy as np
    import plan
    import torch
    from einops import rearrange
    from utils import move_to_device

    if not torch.cuda.is_available():
        raise RuntimeError("The Push-T collector requires CUDA")

    seed = 10000 + episode
    partition = episode_partition(episode)
    capture_at = {1, (iterations + 1) // 2, iterations}
    dataset_target = "datasets.pusht_dset.load_pusht_slice_train_val"
    call = hydra.utils.call

    def use_train_episodes(config, *args, **kwargs):
        result = call(config, *args, **kwargs)
        if config.get("_target_") == dataset_target:
            slices, datasets = result
            return slices, {**datasets, "valid": datasets["train"]}
        return result

    class CollectionWorkspace(plan.PlanWorkspace):
        def sample_traj_segment_from_dset(self, traj_len):
            if not 0 <= episode < len(self.dset):
                raise ValueError(f"Episode must be in 0..{len(self.dset) - 1}")
            max_offset = int(self.dset.get_seq_length(episode)) - traj_len
            if max_offset < 0:
                raise ValueError(f"Episode {episode} is too short for {traj_len} frames")
            self.offset = int(np.random.default_rng(seed).integers(max_offset + 1))
            frames = range(self.offset, self.offset + traj_len)
            obs, acts, states, info = self.dset.get_frames(episode, frames)
            return [obs], [states.numpy()], [acts[:-1]], [info]

        @torch.no_grad()
        def perform_planning(self):
            self.wm.eval()
            cem = self.planner.sub_planner
            cem.evaluator = None
            cem.opt_steps = iterations
            rollout, objective = self.wm.rollout, cem.objective_fn
            ranks = candidate_ranks(cem.num_samples, cem.topk)
            samples = []
            current_action = None
            iteration = 0

            def capture_rollout(obs_0, act):
                nonlocal current_action
                current_action = act
                return rollout(obs_0=obs_0, act=act)

            def capture_cost(predicted, goal):
                nonlocal iteration
                iteration += 1
                losses = objective(predicted, goal)
                if iteration in capture_at:
                    order = torch.argsort(losses)
                    for rank in ranks:
                        idx = order[rank - 1]
                        future = {key: value[idx, 1:].clone() for key, value in predicted.items()}
                        samples.append((iteration, rank, current_action[idx].clone(), future))
                return losses

            self.wm.rollout = capture_rollout
            cem.objective_fn = capture_cost
            try:
                cem.plan(self.obs_0, self.obs_g)
            finally:
                self.wm.rollout = rollout
                cem.objective_fn = objective
            assert iteration == iterations
            self.save_examples(samples, objective)
            return {"samples": len(samples) * self.goal_H}

        def save_examples(self, samples, objective):
            preprocessor = self.data_preprocessor

            def encode(obs):
                return self.wm.encode_obs(move_to_device(preprocessor.transform_obs(obs), self.device))

            def pool(visual):
                side = isqrt(visual.shape[-2])
                grid = rearrange(visual, "b (h w) d -> b d h w", h=side, w=side)
                return torch.nn.functional.adaptive_avg_pool2d(grid, (2, 2)).flatten(1).cpu().numpy()

            start, goal = encode(self.obs_0), encode(self.obs_g)
            horizon = self.goal_H
            goal_batch = {key: value.expand(horizon, *value.shape[1:]) for key, value in goal.items()}

            def score(embeddings):
                return objective({key: val.unsqueeze(1) for key, val in embeddings.items()}, goal_batch).cpu().numpy()

            context = {
                "start_visual": np.repeat(pool(start["visual"][:, -1]), horizon, axis=0),
                "goal_visual": np.repeat(pool(goal["visual"][:, -1]), horizon, axis=0),
                "start_proprio": np.repeat(start["proprio"][0].cpu().numpy(), horizon, axis=0),
                "goal_proprio": np.repeat(goal["proprio"][0].cpu().numpy(), horizon, axis=0),
            }
            rows = []
            for iteration, rank, actions, imagined in samples:
                assert imagined["visual"].shape[0] == horizon
                env_actions = rearrange(actions.cpu(), "t (f d) -> 1 (t f) d", f=self.frameskip)
                env_actions = preprocessor.denormalize_actions(env_actions).numpy()
                observations, _ = self.env.rollout(self.eval_seed, self.state_0, env_actions)
                # Environment and world model each include the initial observation at index zero.
                observed = {key: value[:, self.frameskip :: self.frameskip] for key, value in observations.items()}
                observed_latents = {key: value[0] for key, value in encode(observed).items()}
                row = prefix_examples(actions.cpu().numpy(), score(imagined), score(observed_latents))
                rows.append({
                    **row, **context,
                    "predicted_visual": pool(imagined["visual"]),
                    "predicted_proprio": imagined["proprio"].cpu().numpy(),
                    "cem_iteration": np.full(horizon, iteration),
                    "candidate_rank": np.full(horizon, rank),
                })

            arrays = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
            with Path("samples.tmp").open("wb") as file:
                np.savez_compressed(file, **arrays)
            Path("samples.tmp").replace("samples.npz")
            save_json(Path("manifest.json"), {
                "dataset_split": "train",
                "risk_partition": partition,
                "episode": episode,
                "offset": self.offset,
                "seed": seed,
                "model_mode": "eval",
                "frameskip": self.frameskip,
                "sample_count": len(arrays["horizon"]),
                "cem_iterations": iterations,
                "capture_iterations": sorted(capture_at),
                "checkout_commit": checkout_commit,
                "source_sha256": source_hashes,
            })

    checkout_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    sources = (Path(__file__).resolve(), ROOT / "04_improvement/src/risk_samples.py",
               UPSTREAM / "plan.py", UPSTREAM / "planning/cem.py")
    source_hashes = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sources}
    output.mkdir(parents=True, exist_ok=False)
    with patch.object(plan, "PlanWorkspace", CollectionWorkspace), patch.object(hydra.utils, "call", use_train_episodes):
        run_case(seed, output, released=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=30, help="Use 1 for a smoke run")
    args = parser.parse_args()
    if args.episode < 0 or not 1 <= args.iterations <= 30:
        parser.error("Expected a non-negative episode and 1–30 iterations")
    collect(args.episode, args.output.resolve(), args.iterations)
