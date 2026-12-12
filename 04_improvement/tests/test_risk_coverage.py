import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_risk_coverage import check_disjoint, coverage, fit_offset


class RiskCoverageTest(unittest.TestCase):
    def test_offset_uses_upper_residual_percentile(self):
        risk = np.zeros(10)
        target = np.arange(10) / 10
        self.assertAlmostEqual(fit_offset(target, risk, 0.9), 0.8)

    def test_keeps_already_conservative_scores(self):
        self.assertEqual(fit_offset(np.zeros(10), np.ones(10), 0.9), 0)

    def test_rejects_heldout_episode_reuse(self):
        for heldout in ([1, 10], [5, 10]):
            with self.assertRaises(ValueError):
                check_disjoint([1, 2], [0, 5], heldout)

    def test_reports_empirical_coverage_on_separate_scores(self):
        target = np.array([0.0, 0.2, 0.3])
        risk = np.zeros(3)
        self.assertAlmostEqual(coverage(target, risk), 1 / 3)
        self.assertAlmostEqual(coverage(target, risk + 0.2), 2 / 3)
