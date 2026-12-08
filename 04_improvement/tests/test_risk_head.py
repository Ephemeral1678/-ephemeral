import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_improvement/src"))

try:
    import torch
except ImportError:  # PyTorch is only required for the CloudStudio checks.
    torch = None

if torch is not None:
    from risk_head import INPUT_DIM, RiskHead, build_risk_input, risk_features


@unittest.skipIf(torch is None, "PyTorch is not installed")
class RiskFeatureBatchTest(unittest.TestCase):
    def context(self, batch):
        return {
            "start_visual": torch.randn(batch, 1536),
            "start_proprio": torch.randn(batch, 10),
            "goal_visual": torch.randn(batch, 1536),
            "goal_proprio": torch.randn(batch, 10),
        }

    def test_single_plan_batch(self):
        features = risk_features(
            **self.context(1),
            predicted_visual=torch.randn(1, 1536),
            predicted_proprio=torch.randn(1, 10),
            actions=torch.randn(1, 5, 10),
        )
        x = build_risk_input(features)
        self.assertEqual(x.shape, (1, INPUT_DIM))
        self.assertEqual(RiskHead()(x).shape, (1,))

    def test_expands_singleton_context_to_candidate_batch(self):
        # Regression: CEM scores batch-1 start/goal context against 300
        # candidate rollouts; the context must be expanded before torch.cat.
        features = risk_features(
            **self.context(1),
            predicted_visual=torch.randn(300, 1536),
            predicted_proprio=torch.randn(300, 10),
            actions=torch.randn(300, 5, 10),
        )
        for name in ("start_visual", "goal_visual", "start_proprio", "goal_proprio"):
            self.assertEqual(features[name].shape[0], 300, name)
        x = build_risk_input(features)
        self.assertEqual(x.shape, (300, INPUT_DIM))
        self.assertEqual(RiskHead()(x).shape, (300,))
        self.assertTrue(torch.equal(features["start_visual"][0], features["start_visual"][-1]))

    def test_pads_action_prefixes(self):
        features = risk_features(
            **self.context(300),
            predicted_visual=torch.randn(300, 1536),
            predicted_proprio=torch.randn(300, 10),
            actions=torch.randn(300, 3, 10),
        )
        self.assertEqual(features["actions"].shape, (300, 50))
        self.assertTrue(torch.equal(features["actions"][:, 30:], torch.zeros(300, 20)))

    def test_rejects_incompatible_context_batch(self):
        with self.assertRaises(ValueError):
            risk_features(
                **self.context(2),
                predicted_visual=torch.randn(300, 1536),
                predicted_proprio=torch.randn(300, 10),
                actions=torch.randn(300, 5, 10),
            )


if __name__ == "__main__":
    unittest.main()
