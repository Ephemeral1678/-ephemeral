import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from screen_pusht_hard import motion, screen


class HardScreenTest(unittest.TestCase):
    def test_wrapped_rotation_and_block_only(self):
        start = np.array([0, 0, 0, 0, np.deg2rad(350)])
        goal = np.array([100, 0, 3, 4, np.deg2rad(10)])
        np.testing.assert_allclose(motion(start, goal), [5, 20])

    def test_exclusion_padding_and_order(self):
        states = np.zeros((5, 27, 5))
        states[:, :, 0] = np.arange(5)[:, None]
        states[:, 25:, 2] = 50
        states[:, 25:, 4] = np.deg2rad([60, 30, 45, 10, 80])[:, None]
        excluded, rows = screen(states, [27, 26, 26, 26, 25], [states[0, 1]])
        self.assertEqual(excluded, [0])
        self.assertEqual([(r["episode"], r["offset"]) for r in rows], [(2, 0), (1, 0)])
        with self.assertRaises(ValueError):
            screen(states, [27] * 5, [np.ones(5)])
