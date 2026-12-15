import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "02_external/dino_wm"
REPRODUCTION = ROOT / "03_reproduction"
sys.path.insert(0, str(ROOT / "04_improvement/src"))
BUDGET = 25
CHECK_INTERVAL = 5

GROUPS = ("original", "risk_only", "fixed_short", "full")


def validate_risk_args(groups, risk_checkpoint, risk_weight, risk_threshold):
    """Return a parser error message for invalid risk group combinations.

    Kept pure so validation can run before the checkpoint is loaded (and
    before the expensive evaluation imports in ``main``).
    """
    if "full" in groups:
        if risk_checkpoint is None:
            return "the full group requires --risk-checkpoint"
        if risk_threshold is None:
            return "the full group requires --risk-threshold"
    if "risk_only" in groups and risk_weight > 0 and risk_checkpoint is None:
        return "risk_only with --risk-weight > 0 requires --risk-checkpoint"
    return None


def check_first_plan_consistency(results, risk_weight):
    """Check paired groups only for groups that actually ran.

    ``results`` is the dict produced in ``perform_planning``; using its keys
    (rather than the requested group list) keeps subset runs such as
    ``--groups risk_only`` from raising ``KeyError``.
    """
    if not results:
        return
    if risk_weight == 0.0:
        first = next(iter(results.values()))["first_plan_sha256"]
        for name, result in results.items():
            if result["first_plan_sha256"] != first:
                raise AssertionError(
                    f"Zero risk weight must reproduce the original first plan; {name} differs"
                )
        return
    for left, right in (("original", "fixed_short"), ("risk_only", "full")):
        if left in results and right in results:
            if results[left]["first_plan_sha256"] != results[right]["first_plan_sha256"]:
                raise AssertionError(
                    f"First CEM plan mismatch between {left} and {right}"
                )


def encode_obs_pooled(wm, preprocessor, device, obs):
    """Encode an observation and pool its final visual/proprio features."""
    from risk_head import pool_visual
    from utils import move_to_device

    trans = move_to_device(preprocessor.transform_obs(obs), device)
    z = wm.encode_obs(trans)
    return pool_visual(z["visual"][:, -1]), z["proprio"][:, -1]


def evaluate(workspace, chunk_steps, task_seed, risk_bundle=None, risk_weight=0.0,
             risk_threshold=None, adaptive=False):
    import numpy as np
    import torch
    from einops import rearrange
    from plan import seed
    from risk_head import pool_visual, risk_features

    cem = workspace.planner.sub_planner
    cem.evaluator = None
    if workspace.frameskip != CHECK_INTERVAL:
        raise ValueError("Expected five environment steps per model step")
    env = workspace.env
    # Reset through the Gym wrapper before preparing the recorded initial state.
    env.workers[0].reset()
    env.prepare(workspace.eval_seed, workspace.state_0)
    seed(task_seed)
    obs = workspace.obs_0
    warm_start = None
    segments = []
    checkpoints = []
    executed = 0
    success = False
    first_plan = None

    device = workspace.device
    preprocessor = workspace.data_preprocessor
    wm = workspace.wm
    use_risk = risk_bundle is not None and (risk_weight > 0 or adaptive)
    goal_visual = goal_proprio = None
    if use_risk:
        goal_visual, goal_proprio = encode_obs_pooled(wm, preprocessor, device, workspace.obs_g)

    while executed < BUDGET and not success:
        remaining = BUDGET - executed
        cem.horizon = remaining // workspace.frameskip

        start_visual = start_proprio = None
        if use_risk:
            start_visual, start_proprio = encode_obs_pooled(wm, preprocessor, device, obs)

        original_rollout = cem.wm.rollout
        original_objective = cem.objective_fn
        risk_state = {"action": None}
        if use_risk and risk_weight > 0:
            def risk_rollout(obs_0, act):
                risk_state["action"] = act
                return original_rollout(obs_0=obs_0, act=act)

            def risk_objective(predicted, goal):
                loss = original_objective(predicted, goal)
                feats = risk_features(
                    start_visual, start_proprio, goal_visual, goal_proprio,
                    pool_visual(predicted["visual"][:, -1]),
                    predicted["proprio"][:, -1],
                    risk_state["action"],
                )
                return loss + risk_weight * risk_bundle.score(feats)

            cem.wm.rollout = risk_rollout
            cem.objective_fn = risk_objective

        try:
            with ExitStack() as scope:
                guards = [scope.enter_context(patch.object(owner, method, side_effect=AssertionError(
                    f"Simulator call during CEM: {method}"
                ))) for owner, method in (
                    (env, "prepare"), (env, "rollout"), (env, "step"),
                    (env, "eval_state"), (workspace.evaluator, "eval_actions"),
                )]
                rollout = scope.enter_context(patch.object(cem.wm, "rollout", wraps=cem.wm.rollout))
                with torch.no_grad():
                    actions, _ = cem.plan(obs_0=obs, obs_g=workspace.obs_g, actions=warm_start)
                sim_calls = sum(guard.call_count for guard in guards)
                if sim_calls or rollout.call_count != cem.opt_steps:
                    raise AssertionError("CEM must use all iterations with zero simulator calls")
        finally:
            cem.wm.rollout = original_rollout
            cem.objective_fn = original_objective

        if first_plan is None:
            first_plan = hashlib.sha256(actions.detach().cpu().numpy().tobytes()).hexdigest()

        # Adaptive replanning decision for the "full" group.
        selected_risk = None
        triggered = False
        if adaptive and risk_bundle is not None:
            from utils import move_to_device

            with torch.no_grad():
                trans_obs = move_to_device(preprocessor.transform_obs(obs), device)
                imagined, _ = wm.rollout(obs_0=trans_obs, act=actions)
                feats = risk_features(
                    start_visual, start_proprio, goal_visual, goal_proprio,
                    pool_visual(imagined["visual"][:, -1]),
                    imagined["proprio"][:, -1],
                    actions,
                )
                selected_risk = float(risk_bundle.score(feats).item())
            triggered = selected_risk > risk_threshold
            execute_chunk = 5 if triggered else remaining
        else:
            execute_chunk = chunk_steps

        models_to_execute = min(execute_chunk, remaining) // workspace.frameskip
        prefix = actions[:, :models_to_execute].detach().cpu()
        warm_start = actions[:, models_to_execute:].detach().clone()
        raw = rearrange(prefix, "b t (f d) -> b (t f) d", f=workspace.frameskip)
        raw = workspace.data_preprocessor.denormalize_actions(raw).numpy()
        start = executed
        for step in range(raw.shape[1]):
            result = env.step(raw[:, step])
            executed += 1
            if executed % CHECK_INTERVAL == 0:
                state = np.stack([entry["state"] for entry in result[-1]])
                metrics = env.eval_state(workspace.state_g, state)
                success = bool(metrics["success"][0])
                checkpoints.append({"step": executed, "success": success,
                                    "state_dist": float(metrics["state_dist"][0])})
                if success:
                    break
        obs = {key: value[None, None] for key, value in result[0][0].items()}
        segments.append({
            "horizon_model_steps": cem.horizon,
            "executed_steps": executed - start,
            "cem_iterations": rollout.call_count,
            "search_simulator_calls": sim_calls,
            "risk_score": selected_risk,
            "risk_threshold": risk_threshold,
            "replan_triggered": triggered,
            "remaining_budget_before": remaining,
            "remaining_budget_after": BUDGET - executed,
        })
        print(f"PROGRESS seed={task_seed} chunk={chunk_steps} round={len(segments)} "
              f"steps={executed} success={success} risk={selected_risk} "
              f"triggered={triggered}", flush=True)
    return {"chunk_steps": chunk_steps, "success": success, "executed_steps": executed,
            "first_plan_sha256": first_plan, "rounds": len(segments), "segments": segments,
            "checkpoints": checkpoints, "risk_weight": risk_weight,
            "risk_threshold": risk_threshold, "adaptive": adaptive}


def main():
    parser = argparse.ArgumentParser(description="Paired Push-T evaluation with model-only CEM")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--risk-checkpoint", type=Path, default=None,
                        help="Trained P90 risk head directory")
    parser.add_argument("--risk-weight", type=float, default=0.0,
                        help="Weight of the risk score in the CEM objective")
    parser.add_argument("--risk-threshold", type=float, default=None,
                        help="Trigger threshold for adaptive replanning in the full group")
    parser.add_argument("--groups", default=",".join(GROUPS),
                        help="Comma-separated subset of original,risk_only,fixed_short,full")
    args = parser.parse_args()
    selected_groups = [g for g in args.groups.split(",") if g]
    for g in selected_groups:
        if g not in GROUPS:
            parser.error(f"Unknown group {g!r}; expected one of {GROUPS}")
    validation_error = validate_risk_args(
        selected_groups, args.risk_checkpoint, args.risk_weight, args.risk_threshold
    )
    if validation_error:
        parser.error(validation_error)

    target_path = args.target.resolve()
    if target_path.suffix == ".npz":
        import torch
        from pusht_snapshot import load_snapshot
        target = load_snapshot(target_path)
        target["gt_actions"] = torch.from_numpy(target["gt_actions"])
    else:
        with target_path.open("rb") as file:
            target = pickle.load(file)
    version = "v3" if "hard_v3" in target else "v2"
    hard = target.get(f"hard_{version}")
    if hard is not None:
        manifest = ROOT / f"04_improvement/results/pusht_hard_{version}/manifest.json"
        entries = json.loads(manifest.read_text())["tasks"]
        digest = hashlib.sha256(target_path.read_bytes()).hexdigest()
        if hard["seed"] != args.seed or not any(
                e["seed"] == args.seed and e["sha256"] == digest for e in entries):
            raise ValueError("Hard task seed or target does not match the frozen manifest")
    output = args.output.resolve()
    risk_checkpoint = args.risk_checkpoint.resolve() if args.risk_checkpoint else None
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    os.environ.setdefault("DATASET_DIR", str(REPRODUCTION / "data"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / ".venv/torch-cache"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(UPSTREAM))
    os.chdir(output)
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import plan
    from risk_head import RiskHeadBundle

    risk_bundle = None
    if risk_checkpoint:
        risk_bundle = RiskHeadBundle.load(risk_checkpoint, device="cpu")

    group_specs = {
        "original": dict(chunk=25, use_risk=False, adaptive=False),
        "risk_only": dict(chunk=25, use_risk=True, adaptive=False),
        "fixed_short": dict(chunk=5, use_risk=False, adaptive=False),
        "full": dict(chunk=25, use_risk=True, adaptive=True),
    }

    class PairedWorkspace(plan.PlanWorkspace):
        def sample_traj_segment_from_dset(self, traj_len):
            if hard is None:
                return super().sample_traj_segment_from_dset(traj_len)
            if version == "v3":
                if traj_len != BUDGET + 1:
                    raise ValueError("Expected 25 synthetic actions")
                # Upstream regenerates the goal, then dump_targets checks the snapshot.
                actions = target["gt_actions"].reshape(BUDGET, 2)
                return [{}], [target["state_0"]], [actions], [{"shape": "T"}]
            i, t = hard["episode"], hard["offset"]
            if traj_len != BUDGET + 1 or t + traj_len > self.dset.get_seq_length(i):
                raise ValueError("Invalid hard v2 window")
            obs, acts, states, info = self.dset.get_frames(i, range(t, t + traj_len))
            return [obs], [states.numpy()], [acts[:-1]], [info]

        def dump_targets(self):
            for key in ("state_0", "state_g", "gt_actions"):
                np.testing.assert_array_equal(getattr(self, key), target[key], err_msg=key)
            for key in ("obs_0", "obs_g"):
                for channel, values in getattr(self, key).items():
                    np.testing.assert_array_equal(values, target[key][channel], err_msg=f"{key}.{channel}")
            print(f"TARGET_MATCH seed={args.seed}", flush=True)

        def perform_planning(self):
            if risk_bundle is not None:
                risk_bundle.to(self.device)
            results = {}
            for name in selected_groups:
                spec = group_specs[name]
                group_bundle = risk_bundle if spec["use_risk"] else None
                weight = args.risk_weight if spec["use_risk"] else 0.0
                threshold = args.risk_threshold if spec["adaptive"] else None
                results[name] = evaluate(
                    self, spec["chunk"], args.seed,
                    risk_bundle=group_bundle, risk_weight=weight,
                    risk_threshold=threshold, adaptive=spec["adaptive"],
                )
            check_first_plan_consistency(results, args.risk_weight)
            result = {"seed": args.seed, "task": target_path.parent.name,
                      "target": str(target_path), "target_verified": True,
                      "budget": BUDGET, "success_check_interval": CHECK_INTERVAL,
                      "risk_weight": args.risk_weight, "risk_threshold": args.risk_threshold,
                      "groups": results}
            result_path.write_text(json.dumps(result, indent=2) + "\n")
            return result

    with hydra.initialize_config_dir(version_base="1.2", config_dir=str(UPSTREAM / "conf")):
        config = hydra.compose(config_name="plan_pusht", overrides=[
            "model_name=pusht", f"ckpt_base_path={REPRODUCTION / 'checkpoints'}",
            f"seed={args.seed}", "n_evals=1", "n_plot_samples=1", "goal_source=dset", "goal_H=5",
        ])
    OmegaConf.save(config, output / "config.yaml", resolve=True)
    options = plan.cfg_to_dict(config)
    options.update(saved_folder=str(output), wandb_logging=False)
    plan.PlanWorkspace = PairedWorkspace
    plan.planning_main(options)


if __name__ == "__main__":
    main()
