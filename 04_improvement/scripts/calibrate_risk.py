"""Calibrate the P90 risk head on the held-out calibration partition.

The calibration partition is every episode whose index is a multiple of five.
Only these tasks are used to lock the CEM risk weight ``lambda`` and the
adaptive-replanning trigger threshold ``tau_threshold``. The training partition
is never touched here.

Decision procedure
------------------
1. Load the trained P90 head and the calibration ``samples.npz`` files.
2. Score every sample and check quantile coverage (target <= risk_pred) should be
   near ``tau`` and that the output scale matches the offline target scale.
3. Measure discrimination: Spearman rank correlation between the risk score and
   the positive error ``target``.
4. Lock the weight by grid search: pick ``lambda`` that maximises the Spearman
   correlation between ``predicted_cost + lambda * risk_pred`` and the observed
   cost. If ``lambda = 0`` is not beaten, keep ``lambda = 0``.
5. Lock the threshold as the 90th percentile of the calibration risk scores
   (about a 10% in-distribution trigger rate) and report the implied rate.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_improvement/src"))
from risk_head import FEATURE_SPEC, RiskHeadBundle
from risk_samples import episode_partition

FEATURE_KEYS = [name for name, _ in FEATURE_SPEC]


def rankdata(a):
    """Return integer ranks of ``a`` (ties get the average rank)."""
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1)
    # average ties
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def load_calibration(runs_dir: Path):
    rows = {key: [] for key in
            ["predicted_cost", "observed_cost", "target"] + FEATURE_KEYS}
    episodes = []
    for episode in sorted(int(p.name.split("_")[1]) for p in runs_dir.glob("episode_*")
                          if p.is_dir() and p.name.split("_")[1].isdigit()):
        if episode_partition(episode) != "calibration":
            continue
        sample = runs_dir / f"episode_{episode}" / "samples.npz"
        if not sample.exists():
            continue
        data = np.load(sample)
        rows["predicted_cost"].append(data["predicted_cost"].astype(np.float32))
        rows["observed_cost"].append(data["observed_cost"].astype(np.float32))
        rows["target"].append(data["target"].astype(np.float32))
        for name in FEATURE_KEYS:
            if name == "actions":
                rows[name].append(data["actions"].reshape(data["actions"].shape[0], -1))
            else:
                rows[name].append(data[name])
        episodes.append(episode)
    if not episodes:
        raise ValueError(f"No calibration episodes found under {runs_dir}")
    arrays = {k: np.concatenate(v, axis=0) for k, v in rows.items()}
    arrays["episodes"] = episodes
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Trained risk head directory")
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="Risk pilot run directory (calibration episodes)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory to write calibration.json")
    parser.add_argument("--threshold-quantile", type=float, default=0.9,
                        help="Quantile of calibration risk scores used as the trigger threshold")
    parser.add_argument("--min-gain", type=float, default=0.02,
                        help="Minimum Spearman gain over lambda=0 required to lock a non-zero weight")
    args = parser.parse_args()

    bundle = RiskHeadBundle.load(args.checkpoint, device="cpu")
    data = load_calibration(args.runs_dir)

    features = {}
    for name in FEATURE_KEYS:
        features[name] = np.asarray(data[name], dtype=np.float32)
    # Score in torch to reuse the bundle's standardization.
    import torch
    with torch.no_grad():
        risk = bundle.score({k: torch.from_numpy(v) for k, v in features.items()}).numpy()

    target = data["target"]
    predicted = data["predicted_cost"]
    observed = data["observed_cost"]

    coverage = float((target <= risk).mean())
    risk_target_spearman = spearman(risk, target)
    risk_error_spearman = spearman(risk, observed - predicted)
    predicted_observed_spearman = spearman(predicted, observed)

    # Lock the weight: grid search over lambda.
    grid = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0]
    ranking = {}
    for lam in grid:
        score = predicted + lam * risk
        ranking[lam] = spearman(score, observed)
    best_lam = max(grid, key=lambda l: (ranking[l], -l) if not np.isnan(ranking[l]) else (-np.inf, -l))
    best_gain = 0.0 if np.isnan(ranking[best_lam]) else ranking[best_lam] - ranking[0.0]
    if best_lam == 0.0 or np.isnan(ranking[best_lam]) or best_gain < args.min_gain:
        locked_lambda = 0.0
        lock_reason = (
            f"best lambda {best_lam} improves Spearman by {best_gain:.4f}, "
            f"below the {args.min_gain} noise floor; risk adds no reliable value over lambda=0"
        )
    else:
        locked_lambda = best_lam
        lock_reason = (
            f"lambda {best_lam} improves Spearman by {best_gain:.4f} over lambda=0"
        )

    # Lock the threshold from the calibration risk distribution.
    threshold = float(np.quantile(risk, args.threshold_quantile))
    trigger_rate = float((risk > threshold).mean())

    result = {
        "checkpoint": str(args.checkpoint),
        "calibration_episodes": data["episodes"],
        "num_calibration_samples": int(len(target)),
        "tau": bundle.tau,
        "coverage": coverage,
        "risk_target_spearman": risk_target_spearman,
        "risk_error_spearman": risk_error_spearman,
        "predicted_observed_spearman": predicted_observed_spearman,
        "risk_summary": {
            "min": float(risk.min()),
            "max": float(risk.max()),
            "mean": float(risk.mean()),
            "p50": float(np.quantile(risk, 0.5)),
            "p90": float(np.quantile(risk, 0.9)),
        },
        "target_summary": {
            "min": float(target.min()),
            "max": float(target.max()),
            "mean": float(target.mean()),
            "p90": float(np.quantile(target, 0.9)),
        },
        "lambda_search": {str(k): v for k, v in ranking.items()},
        "best_lambda_gain": best_gain,
        "min_gain": args.min_gain,
        "locked_lambda": locked_lambda,
        "lock_reason": lock_reason,
        "threshold_quantile": args.threshold_quantile,
        "locked_threshold": threshold,
        "trigger_rate_at_threshold": trigger_rate,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
