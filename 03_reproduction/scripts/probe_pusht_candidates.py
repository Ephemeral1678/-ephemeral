"""Replay selected CEM candidates for one saved Push-T benchmark case."""

import argparse
import json
import pickle
import sys
from pathlib import Path

from benchmark_pusht import FIRST_SEED, SUCCESS_KEY, UPSTREAM, run_case, save_json


def probe(seed, reference, output):
    sys.path.insert(0, str(UPSTREAM))
    import numpy as np
    import plan
    import torch
    from utils import move_to_device

    original = json.loads((reference / f"case_{seed - FIRST_SEED + 1:02d}" / "result.json").read_text())
    assert original["seed"] == seed
    with (reference / original["attempt"] / "plan_targets.pkl").open("rb") as file:
        target = pickle.load(file)

    class ProbeWorkspace(plan.PlanWorkspace):
        def dump_targets(self):
            for key in ("state_0", "state_g", "gt_actions"):
                np.testing.assert_array_equal(getattr(self, key), target[key], err_msg=key)
            for key in ("obs_0", "obs_g"):
                for channel, values in getattr(self, key).items():
                    np.testing.assert_array_equal(values, target[key][channel], err_msg=channel)
            super().dump_targets()

        def perform_planning(self):
            self.planner.max_iter = 1
            planner = self.planner.sub_planner
            rollout = self.wm.rollout
            objective = planner.objective_fn
            ranks = (1, 2, 3, 4, 5, 10, 20, 30)
            sampled = None
            latest = []
            iterations = 0

            def record_rollout(obs_0, act):
                nonlocal sampled
                if len(act) == planner.num_samples:
                    sampled = act
                return rollout(obs_0=obs_0, act=act)

            def record_objective(prediction, goal):
                nonlocal latest, iterations
                loss = objective(prediction, goal)
                ordered = torch.argsort(loss)
                latest = [(str(rank), sampled[ordered[rank - 1]].detach().clone()) for rank in ranks]
                iterations += 1
                return loss

            self.wm.rollout = record_rollout
            planner.objective_fn = record_objective
            try:
                baseline = super().perform_planning()
            finally:
                self.wm.rollout = rollout
                planner.objective_fn = objective

            evaluator = self.evaluator
            assert self.planner.iter == 1 and self.frameskip == 5
            selected = self.planner.planned_actions[0][0]
            assert selected.shape[0] * self.frameskip == 25
            assert baseline[SUCCESS_KEY] == original["success_at_25"]

            def encode(obs):
                return self.wm.encode_obs(prepare(obs))

            def prepare(obs):
                return move_to_device(self.data_preprocessor.transform_obs(obs), evaluator.device)

            rows = []
            decoder = self.wm.decoder
            self.wm.decoder = None
            try:
                with torch.no_grad():
                    init = prepare(self.obs_0)
                    goal = encode(self.obs_g)
                    for rank, action in [("selected", selected), *latest]:
                        action = action.unsqueeze(0)
                        imagined, _ = rollout(obs_0=init, act=action)
                        metrics, passed, observations, states = evaluator.eval_actions(action)
                        actual = encode({key: value[:, -1:] for key, value in observations.items()})
                        delta = np.ravel(states[0, -1]) - np.ravel(self.state_g[0])
                        angle = abs(np.rad2deg((delta[4] + np.pi) % (2 * np.pi) - np.pi))
                        position = np.linalg.norm(delta[:4])
                        assert bool(passed[0]) == (position < 20 and angle < 20)
                        rows.append({
                            "candidate": rank,
                            "predicted_cost": objective(imagined, goal).item(),
                            "observed_cost": objective(actual, goal).item(),
                            "position_error": float(position),
                            "angle_error_deg": float(angle),
                            "visual_prediction_error": metrics["mean_div_visual_emb"],
                            "success": bool(passed[0]),
                        })
            finally:
                self.wm.decoder = decoder
            assert len(rows) == 1 + len(ranks) and rows[0]["success"] == bool(baseline[SUCCESS_KEY])
            result = {"seed": seed, "steps": 25, "target_verified": True,
                      "cem_iterations": iterations, "reference_attempt": original["attempt"],
                      "candidates": rows}
            save_json(Path("probe.json"), result)
            return baseline

    plan.PlanWorkspace = ProbeWorkspace
    output.mkdir(parents=True, exist_ok=False)
    run_case(seed, output, released=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.seed, args.reference.resolve(), args.output.resolve())
