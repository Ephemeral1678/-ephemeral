import unittest

import numpy as np

from risk_samples import candidate_ranks, episode_partition, prefix_examples


class RiskSamplesTest(unittest.TestCase):
    def test_whole_episode_partition_is_stable(self):
        self.assertEqual(episode_partition(0), "calibration")
        self.assertEqual(episode_partition(11), "train")
        self.assertEqual(episode_partition(15), "calibration")

    def test_prefix_labels_and_hidden_future_actions(self):
        actions = np.arange(1, 11, dtype=np.float32).reshape(5, 2)
        result = prefix_examples(actions, [0.5, 0.1, 0.2, 0.4, 1], [0.25, 0.4, 0.2, 0.9, 1.5])
        np.testing.assert_array_equal(result["horizon"], [1, 2, 3, 4, 5])
        np.testing.assert_array_equal(result["actions"][1, :2], actions[:2])
        np.testing.assert_array_equal(result["actions"][1, 2:], np.zeros((3, 2)))
        np.testing.assert_array_equal(result["actions"][-1], actions)
        np.testing.assert_allclose(result["target"], [0, 0.3, 0, 0.5, 0.5])

    def test_misaligned_costs_and_non_finite_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            prefix_examples(np.zeros((5, 2)), [1, 2], [1, 2])
        with self.assertRaises(ValueError):
            prefix_examples(np.zeros((1, 2)), [0], [np.nan])

    def test_candidate_ranks_include_elites_and_median(self):
        self.assertEqual(candidate_ranks(300, 30), (1, 15, 30, 150))
        self.assertEqual(candidate_ranks(4, 2), (1, 2))


if __name__ == "__main__":
    unittest.main()
