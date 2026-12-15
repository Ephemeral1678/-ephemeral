import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_pusht_hard import verify_steps


class ReachabilityTest(unittest.TestCase):
    def replay(self, hits):
        env = Mock()
        env.workers = [Mock()]
        start = np.zeros((1, 7))
        goal = np.array([[0, 0, 60, 0, 1., 0, 0]])
        target = dict(state_0=start, state_g=goal, obs_0={"x": np.array([[0]])},
                      obs_g={"x": np.array([[1]])})
        env.prepare.return_value = ({"x": np.array([0])}, start)
        env.step.return_value = ([{"x": 1}], [{"state": goal[0]}])
        env.eval_state.side_effect = [{"success": [i in hits]} for i in range(0, 26, 5)]
        row = verify_steps(env, target, np.zeros((1, 25, 2)))
        self.assertEqual(env.step.call_count, 25)
        return row

    def test_records_first_hit_and_requires_final_success(self):
        row = self.replay({20, 25})
        self.assertTrue(row["passed"])
        self.assertEqual(row["first_success"], 20)
        self.assertFalse(self.replay({20})["passed"])
        self.assertFalse(self.replay({0, 25})["passed"])
