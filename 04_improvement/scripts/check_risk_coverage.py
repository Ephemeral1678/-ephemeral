"""Fit a P90 score offset and measure coverage on unused Push-T episodes."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def fit_offset(target, risk, quantile):
    # Empirical upper residual quantile. Prefixes within an episode are correlated.
    residual = target - risk
    index = math.ceil(quantile * len(residual)) - 1
    return max(0.0, float(np.partition(residual, index)[index]))


def coverage(target, risk):
    return float(np.mean(target <= risk))


def check_disjoint(train, calibration, heldout):
    seen = set(train) | set(calibration)
    overlap = seen.intersection(heldout) | set(train).intersection(calibration)
    if overlap:
        raise ValueError(f"Episode overlap between partitions: {sorted(overlap)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--heldout-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    calibration = json.loads(args.calibration.read_text())
    checkpoint = Path(calibration["checkpoint"])
    config = json.loads((checkpoint / "config.json").read_text())
    calibration_ids = calibration["calibration_episodes"]
    calibration_dirs = [args.pilot_dir / f"episode_{i}" for i in calibration_ids]
    heldout_dirs = sorted(p.parent for p in args.heldout_dir.glob("episode_*/manifest.json"))
    if not heldout_dirs:
        parser.error("No held-out episode manifests found")

    def manifest(directory):
        data = json.loads((directory / "manifest.json").read_text())
        if data["dataset_split"] != "train" or directory.name != f"episode_{data['episode']}":
            raise ValueError(f"Unexpected dataset split or episode ID at {directory}")
        return data

    calibration_manifests = [manifest(directory) for directory in calibration_dirs]
    heldout_manifests = [manifest(directory) for directory in heldout_dirs]
    heldout_ids = sorted(data["episode"] for data in heldout_manifests)
    check_disjoint(config["train_episodes"], calibration_ids, heldout_ids)
    protocol_keys = ("frameskip", "cem_iterations", "capture_iterations", "model_mode")
    reference = calibration_manifests[0]
    for data in calibration_manifests + heldout_manifests:
        if any(data[key] != reference[key] for key in protocol_keys):
            raise ValueError(f"Collection protocol mismatch for episode {data['episode']}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch
    from risk_head import FEATURE_SPEC, RiskHeadBundle

    bundle = RiskHeadBundle.load(checkpoint, device="cpu")

    def collect_scores(directories):
        targets, scores, horizons = [], [], []
        for directory in directories:
            with np.load(directory / "samples.npz") as samples:
                target = samples["target"].astype(np.float64)
                features = {
                    key: torch.from_numpy(samples[key].reshape(len(target), width).astype(np.float32))
                    for key, width in FEATURE_SPEC
                }
                risk = bundle.score(features).numpy().astype(np.float64)
                if risk.shape != target.shape or not len(target) or not (
                    np.isfinite(target).all() and np.isfinite(risk).all()
                ):
                    raise ValueError(f"Invalid targets or scores at {directory}")
                targets.append(target)
                scores.append(risk)
                horizons.append(samples["horizon"])
        return tuple(np.concatenate(blocks) for blocks in (targets, scores, horizons))

    quantile = bundle.tau
    cal_target, cal_risk, _ = collect_scores(calibration_dirs)
    offset = fit_offset(cal_target, cal_risk, quantile)
    target, risk, horizon = collect_scores(heldout_dirs)

    def metrics(y, pred):
        return {"samples": len(y), "coverage_before": coverage(y, pred),
                "coverage_after": coverage(y, pred + offset)}

    report = {
        "checkpoint": str(checkpoint), "target_coverage": quantile, "offset": offset,
        "calibration_episodes": calibration_ids, "heldout_episodes": heldout_ids,
        "calibration": metrics(cal_target, cal_risk), "heldout": metrics(target, risk),
        "heldout_by_horizon": {
            str(h): metrics(target[horizon == h], risk[horizon == h]) for h in np.unique(horizon)
        },
    }
    report["heldout_met_target"] = report["heldout"]["coverage_after"] >= quantile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
