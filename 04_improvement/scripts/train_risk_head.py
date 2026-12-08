"""Train the P90 quantile risk head on the risk pilot's training partition.

The training partition is every episode whose index is NOT a multiple of five
(``risk_samples.episode_partition``). The multiples of five are held out for
calibration and are never seen during fitting.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_improvement/src"))
from risk_head import FEATURE_SPEC, RiskHead, RiskHeadBundle, quantile_loss
from risk_samples import episode_partition

FEATURE_KEYS = [name for name, _ in FEATURE_SPEC]


def load_partition(runs_dir: Path, partition: str):
    """Load and concatenate (features, target) for one risk partition."""
    feature_blocks = []
    targets = []
    episodes = []
    for episode in sorted(int(p.name.split("_")[1]) for p in runs_dir.glob("episode_*")
                          if p.is_dir() and p.name.split("_")[1].isdigit()):
        if episode_partition(episode) != partition:
            continue
        sample = runs_dir / f"episode_{episode}" / "samples.npz"
        if not sample.exists():
            continue
        data = np.load(sample)
        blocks = []
        for name in FEATURE_KEYS:
            if name == "actions":
                blocks.append(data["actions"].reshape(data["actions"].shape[0], -1))
            else:
                blocks.append(data[name])
        feature_blocks.append(np.concatenate(blocks, axis=1).astype(np.float32))
        targets.append(data["target"].astype(np.float32))
        episodes.append(episode)
    if not feature_blocks:
        raise ValueError(f"No {partition} episodes found under {runs_dir}")
    X = np.concatenate(feature_blocks, axis=0)
    y = np.concatenate(targets, axis=0)
    return X, y, episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True,
                        help="Risk pilot run directory (contains episode_*/samples.npz)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Checkpoint directory, e.g. 04_improvement/checkpoints/risk_head/p90")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-frac", type=float, default=0.1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    X, y, train_episodes = load_partition(args.runs_dir, "train")
    print(f"train partition: {len(train_episodes)} episodes, {X.shape[0]} samples", flush=True)

    # Per-feature standardization using only the training partition.
    feature_mean = X.mean(axis=0)
    feature_std = X.std(axis=0) + 1e-6
    Xs = (X - feature_mean) / feature_std

    # Hold out a small validation slice for early-stopping reporting.
    n = Xs.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * args.val_frac))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    X_train = torch.from_numpy(Xs[train_idx])
    y_train = torch.from_numpy(y[train_idx])
    X_val = torch.from_numpy(Xs[val_idx])
    y_val = torch.from_numpy(y[val_idx])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = RiskHead(hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)

    X_train, y_train = X_train.to(device), y_train.to(device)
    X_val, y_val = X_val.to(device), y_val.to(device)

    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        optimizer.zero_grad()
        loss = quantile_loss(head(X_train), y_train, tau=args.tau)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            head.eval()
            with torch.no_grad():
                val_loss = quantile_loss(head(X_val), y_val, tau=args.tau).item()
                # Constant baseline: the empirical tau-quantile of the train targets.
                base = torch.quantile(y_train, args.tau).item()
                base_val_loss = quantile_loss(
                    torch.full_like(y_val, base), y_val, tau=args.tau
                ).item()
            history.append({"epoch": epoch, "train_loss": loss.item(),
                            "val_loss": val_loss, "baseline_val_loss": base_val_loss})
            print(f"epoch {epoch:>4d} train={loss.item():.5f} "
                  f"val={val_loss:.5f} baseline={base_val_loss:.5f}", flush=True)

    head.eval()
    with torch.no_grad():
        pred = head(X_val).cpu().numpy()
        coverage = float((y_val.cpu().numpy() <= pred).mean())
        baseline_coverage = float((y_val.cpu().numpy() <= base).mean())

    metadata = {
        "partition": "train",
        "train_episodes": train_episodes,
        "num_train_samples": int(n - n_val),
        "num_val_samples": int(n_val),
        "tau": args.tau,
        "hidden": args.hidden,
        "epochs": args.epochs,
        "lr": args.lr,
        "final_val_loss": history[-1]["val_loss"],
        "baseline_val_loss": base,
        "val_coverage": coverage,
        "baseline_constant": base,
        "baseline_val_coverage": baseline_coverage,
        "train_constant_quantile": float(torch.quantile(y_train, args.tau).item()),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    bundle = RiskHeadBundle(
        head.cpu(),
        torch.from_numpy(feature_mean),
        torch.from_numpy(feature_std),
        tau=args.tau,
        hidden=args.hidden,
        metadata=metadata,
    )
    bundle.save(args.output)
    (args.output / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"saved risk head to {args.output}", flush=True)
    print(f"val coverage={coverage:.3f} (constant={baseline_coverage:.3f})", flush=True)


if __name__ == "__main__":
    main()
