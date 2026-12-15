import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_pusht_hard import LIMIT, eligible, proposal


class SyntheticTest(unittest.TestCase):
    def test_deterministic_distinct_starts_and_clearance(self):
        starts = set()
        for i in range(30001, 30001 + LIMIT):
            start, actions = proposal(i)
            starts.add(tuple(start))
            self.assertEqual(actions.shape, (25, 2))
            a = start[4]
            gap = (start[:2] - start[2:4]) @ [-np.sin(a), np.cos(a)]
            self.assertLess(gap, -15)
            self.assertTrue(eligible_start(start))
        self.assertEqual(len(starts), LIMIT)
        np.testing.assert_array_equal(actions, proposal(30000 + LIMIT)[1])

    def test_dual_condition_and_intermediate_boundary(self):
        states = np.tile([150., 150., 250., 250., 0., 0., 0.], (26, 1))
        states[-1, 2] += 50
        self.assertFalse(eligible(states))
        states[-1, 4] = np.deg2rad(45)
        self.assertTrue(eligible(states))
        states[10, 3] = 450
        self.assertFalse(eligible(states))
        states[10, 3] = 250
        states[-1, 2] = 270
        self.assertFalse(eligible(states))


def eligible_start(state):
    return np.all((state[:2] > 22) & (state[:2] < 490))
