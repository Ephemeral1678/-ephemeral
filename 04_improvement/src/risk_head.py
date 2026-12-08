"""P90 quantile risk head for Push-T CEM planning.

The head predicts the 90th percentile of the positive goal-cost error

    target = max(0, observed_cost - predicted_cost)

given the current observation, the goal observation, the imagined final
observation and the candidate action prefix. It is a lightweight MLP trained
with the pinball (quantile) loss.

Feature contract (canonical order). Offline collection
(``scripts/collect_pusht_risk.py``) and online inference must use exactly this
order and these shapes:

    start_visual        (..., 1536)  pooled 2x2 DINOv2 patch tokens of current obs
    goal_visual         (..., 1536)  pooled 2x2 DINOv2 patch tokens of goal obs
    predicted_visual    (..., 1536)  pooled 2x2 DINOv2 patch tokens of imagined final frame
    start_proprio       (..., 10)    proprio embedding of current obs
    goal_proprio        (..., 10)    proprio embedding of goal obs
    predicted_proprio   (..., 10)    proprio embedding of imagined final frame
    actions             (..., 50)    5 model steps x 10 action dims, future-masked
"""

from __future__ import annotations

import json
from math import isqrt
from pathlib import Path

import torch
import torch.nn as nn
from einops import rearrange

HORIZON = 5
ACTION_DIM = 10        # action_dim (2 physical dims) * frameskip (5)
VISUAL_DIM = 1536      # DINOv2 emb dim 384 * 2 * 2 pooled bins
PROPRIO_DIM = 10       # proprio_emb_dim

FEATURE_SPEC = [
    ("start_visual", VISUAL_DIM),
    ("goal_visual", VISUAL_DIM),
    ("predicted_visual", VISUAL_DIM),
    ("start_proprio", PROPRIO_DIM),
    ("goal_proprio", PROPRIO_DIM),
    ("predicted_proprio", PROPRIO_DIM),
    ("actions", HORIZON * ACTION_DIM),
]
INPUT_DIM = sum(dim for _, dim in FEATURE_SPEC)


def pool_visual(visual: torch.Tensor) -> torch.Tensor:
    """Pool (b, num_patches, d) patch tokens to (b, 2 * 2 * d).

    Mirrors ``scripts/collect_pusht_risk.py`` exactly: reshape the patch grid to
    (b, d, h, w), average-pool to a 2x2 spatial grid and flatten to one vector.
    """
    side = isqrt(visual.shape[-2])
    grid = rearrange(visual, "b (h w) d -> b d h w", h=side, w=side)
    return torch.nn.functional.adaptive_avg_pool2d(grid, (2, 2)).flatten(1)


def pad_actions(actions: torch.Tensor, horizon: int = HORIZON) -> torch.Tensor:
    """Zero-pad an action prefix (..., t, d) to (..., horizon, d)."""
    t = actions.shape[-2]
    if t >= horizon:
        return actions[..., :horizon, :]
    shape = list(actions.shape[:-2]) + [horizon - t, actions.shape[-1]]
    pad = torch.zeros(*shape, dtype=actions.dtype, device=actions.device)
    return torch.cat([actions, pad], dim=-2)


def _match_batch(feature: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Broadcast a singleton context batch to the candidate batch size.

    Offline samples repeat the start/goal context once per prefix, while
    online CEM scores one shared context against many candidate rollouts.
    Expanding batch-1 context keeps both paths on the same feature contract.
    """
    if feature.shape[0] == batch_size:
        return feature
    if feature.shape[0] == 1:
        return feature.expand(batch_size, *feature.shape[1:])
    raise ValueError(
        f"Cannot broadcast feature batch {feature.shape[0]} to candidate batch {batch_size}"
    )


def build_risk_input(features: dict) -> torch.Tensor:
    """Concatenate feature blocks in the canonical ``FEATURE_SPEC`` order."""
    return torch.cat([features[name] for name, _ in FEATURE_SPEC], dim=-1)


def risk_features(
    start_visual,
    start_proprio,
    goal_visual,
    goal_proprio,
    predicted_visual,
    predicted_proprio,
    actions,
) -> dict:
    """Assemble the canonical feature dict from per-block batch tensors.

    ``actions`` has shape (..., t, ACTION_DIM) with t <= HORIZON and is zero
    padded to HORIZON steps; the remaining blocks are already pooled/flat.
    Start/goal blocks with a singleton batch are expanded to the candidate
    batch size so one context can be scored against many candidates.
    """
    batch_size = predicted_visual.shape[0]
    actions = pad_actions(actions)
    return {
        "start_visual": _match_batch(start_visual, batch_size),
        "goal_visual": _match_batch(goal_visual, batch_size),
        "predicted_visual": predicted_visual,
        "start_proprio": _match_batch(start_proprio, batch_size),
        "goal_proprio": _match_batch(goal_proprio, batch_size),
        "predicted_proprio": predicted_proprio,
        "actions": actions.flatten(-2),
    }


class RiskHead(nn.Module):
    """Small MLP mapping the concatenated features to a scalar P90 error."""

    def __init__(self, input_dim: int = INPUT_DIM, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def quantile_loss(y_pred: torch.Tensor, y_true: torch.Tensor, tau: float = 0.9):
    """Pinball (quantile) loss."""
    error = y_true - y_pred
    return torch.mean(torch.maximum(tau * error, (tau - 1) * error))


class RiskHeadBundle:
    """Risk head plus the feature standardization statistics and metadata."""

    def __init__(self, head, feature_mean, feature_std, tau=0.9, hidden=256, metadata=None):
        self.head = head
        self.feature_mean = feature_mean  # (input_dim,)
        self.feature_std = feature_std    # (input_dim,)
        self.tau = tau
        self._hidden = hidden
        self.metadata = metadata or {}

    def to(self, device):
        self.head = self.head.to(device)
        return self

    def eval(self):
        self.head.eval()
        return self

    @torch.no_grad()
    def score(self, features: dict) -> torch.Tensor:
        x = build_risk_input(features)
        x = (x - self.feature_mean.to(x.device)) / self.feature_std.to(x.device)
        return self.head(x)

    def save(self, directory: Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.head.state_dict(), directory / "risk_head.pt")
        torch.save(
            {"feature_mean": self.feature_mean, "feature_std": self.feature_std},
            directory / "risk_stats.pt",
        )
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "tau": self.tau,
                    "input_dim": INPUT_DIM,
                    "feature_spec": FEATURE_SPEC,
                    "hidden": self._hidden,
                    **self.metadata,
                },
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def load(cls, directory: Path, device="cpu"):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        head = RiskHead(input_dim=config["input_dim"], hidden=config.get("hidden", 256))
        head.load_state_dict(torch.load(directory / "risk_head.pt", map_location=device))
        head.to(device).eval()
        stats = torch.load(directory / "risk_stats.pt", map_location=device)
        return cls(
            head,
            stats["feature_mean"],
            stats["feature_std"],
            tau=config["tau"],
            hidden=config.get("hidden", 256),
            metadata=config,
        )
