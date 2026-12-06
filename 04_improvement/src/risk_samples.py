"""Data contract for positive goal-cost error on Push-T action prefixes."""

import numpy as np


def episode_partition(episode):
    return "calibration" if episode % 5 == 0 else "train"


def candidate_ranks(sample_count, elite_count):
    return tuple(sorted({1, max(1, elite_count // 2), elite_count, sample_count // 2}))


def prefix_examples(actions, predicted_cost, observed_cost):
    steps = np.arange(1, len(actions) + 1, dtype=np.int64)
    predicted_cost = np.asarray(predicted_cost, dtype=np.float32)
    observed_cost = np.asarray(observed_cost, dtype=np.float32)
    if predicted_cost.shape != steps.shape or observed_cost.shape != steps.shape:
        raise ValueError("Costs must contain one value per action prefix")
    if not np.isfinite(predicted_cost).all() or not np.isfinite(observed_cost).all():
        raise ValueError("Costs must be finite")
    visible = np.arange(len(actions))[None, :] < steps[:, None]
    return {
        "horizon": steps,
        "actions": np.where(visible[:, :, None], actions[None, :, :], 0),
        "predicted_cost": predicted_cost,
        "observed_cost": observed_cost,
        "target": np.maximum(0, observed_cost - predicted_cost),
    }
