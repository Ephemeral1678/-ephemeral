import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "04_improvement/scripts"))

from eval_pusht import check_first_plan_consistency, validate_risk_args


def plan(sha):
    return {"first_plan_sha256": sha}


class ValidateRiskArgsTest(unittest.TestCase):
    def test_full_requires_checkpoint(self):
        message = validate_risk_args(["full"], None, 0.0, 0.19)
        self.assertIsNotNone(message)
        self.assertIn("risk-checkpoint", message)

    def test_full_requires_threshold(self):
        message = validate_risk_args(["full"], Path("ckpt"), 0.0, None)
        self.assertIsNotNone(message)
        self.assertIn("risk-threshold", message)

    def test_full_with_checkpoint_and_threshold(self):
        self.assertIsNone(validate_risk_args(["full"], Path("ckpt"), 0.0, 0.19))

    def test_risk_only_nonzero_weight_requires_checkpoint(self):
        message = validate_risk_args(["risk_only"], None, 0.5, None)
        self.assertIsNotNone(message)
        self.assertIn("risk-checkpoint", message)

    def test_risk_only_zero_weight_without_checkpoint(self):
        self.assertIsNone(validate_risk_args(["risk_only"], None, 0.0, None))

    def test_old_two_group_entry_needs_nothing(self):
        self.assertIsNone(validate_risk_args(["original", "fixed_short"], None, 0.0, None))


class FirstPlanConsistencyTest(unittest.TestCase):
    def test_single_risk_group_does_not_raise(self):
        # Regression: selecting only risk_only/full with lambda > 0 used to
        # raise KeyError when checking the missing partner group.
        check_first_plan_consistency({"risk_only": plan("a")}, 1.0)
        check_first_plan_consistency({"full": plan("a")}, 1.0)

    def test_unpaired_subset_does_not_raise(self):
        check_first_plan_consistency({"original": plan("a"), "risk_only": plan("b")}, 1.0)

    def test_risk_pair_must_match(self):
        check_first_plan_consistency({"risk_only": plan("a"), "full": plan("a")}, 1.0)
        with self.assertRaises(AssertionError):
            check_first_plan_consistency({"risk_only": plan("a"), "full": plan("b")}, 1.0)

    def test_risk_free_pair_must_match(self):
        check_first_plan_consistency({"original": plan("a"), "fixed_short": plan("a")}, 1.0)
        with self.assertRaises(AssertionError):
            check_first_plan_consistency({"original": plan("a"), "fixed_short": plan("b")}, 1.0)

    def test_zero_weight_checks_every_actual_group(self):
        check_first_plan_consistency(
            {"original": plan("a"), "fixed_short": plan("a"), "risk_only": plan("a")}, 0.0
        )
        with self.assertRaises(AssertionError):
            check_first_plan_consistency({"original": plan("a"), "fixed_short": plan("b")}, 0.0)

    def test_empty_results_are_ignored(self):
        check_first_plan_consistency({}, 1.0)


if __name__ == "__main__":
    unittest.main()
