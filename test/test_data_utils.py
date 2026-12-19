from __future__ import annotations

import os
import sys
import unittest

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from learning.data_utils import build_dataset_features, format_dataset_frame, make_random_batch_sampler
from systems.dynamics.point_mass_system import PointMassSystem

HORIZON = 4
HISTORY = 5


class RandomBatchSamplerTests(unittest.TestCase):
    def test_random_batch_sampler_is_deterministic_covers_all_indices_and_reshuffles(self) -> None:
        sampler_a = make_random_batch_sampler(10, batch_size=4, seed=7)
        sampler_b = make_random_batch_sampler(10, batch_size=4, seed=7)
        batches_a0 = list(sampler_a)
        batches_b0 = list(sampler_b)
        self.assertEqual(len(sampler_a), 3)
        self.assertEqual(batches_a0, batches_b0)
        self.assertEqual(sorted(idx for batch in batches_a0 for idx in batch), list(range(10)))
        batches_a1 = list(sampler_a)
        self.assertEqual(sorted(idx for batch in batches_a1 for idx in batch), list(range(10)))
        self.assertNotEqual(batches_a0, batches_a1)


class DatasetFormatTests(unittest.TestCase):
    """The dataset of a point mass in 2-D: environment 2, state 6, history of HISTORY positions, plan of HORIZON positions."""

    def setUp(self) -> None:
        self.simulator = PointMassSystem({"goal": [0.5, 0.0]})

    def test_the_features_describe_the_three_observations_and_the_flat_plan(self) -> None:
        features = build_dataset_features(self.simulator, HORIZON, HISTORY)

        self.assertEqual(set(features), {"observation.environment_state", "observation.state", "observation.history", "action"})
        self.assertEqual(features["observation.environment_state"]["shape"], (2,))
        self.assertEqual(features["observation.state"]["shape"], (6,))
        self.assertEqual(features["observation.history"]["shape"], (HISTORY * 2,))
        self.assertEqual(features["action"]["shape"], (HORIZON * 2,))
        for feature in features.values():
            self.assertEqual(len(feature["names"]), feature["shape"][0])

    def test_a_frame_carries_the_observation_and_the_plan_flattened_row_by_row(self) -> None:
        state = np.array([0.1, 0.2, 0.0, 0.0, 0.0, 0.0])
        history = np.arange(HISTORY * 2, dtype=float)
        positions = np.arange(HORIZON * 2, dtype=float).reshape(HORIZON, 2)

        frame = format_dataset_frame(self.simulator, self.simulator.observe(state), history, positions)

        self.assertEqual(set(frame), {"observation.environment_state", "observation.state", "observation.history", "action"})
        np.testing.assert_allclose(frame["observation.environment_state"], [0.4, -0.2], atol=1e-6)
        np.testing.assert_array_equal(frame["observation.history"], history)
        self.assertEqual(frame["action"].dtype, np.float32)
        np.testing.assert_array_equal(frame["action"], positions.reshape(-1))

    def test_a_plan_that_is_not_one_row_of_positions_per_step_is_rejected(self) -> None:
        state = np.zeros(6)
        with self.assertRaises(ValueError):
            format_dataset_frame(self.simulator, self.simulator.observe(state), np.zeros(HISTORY * 2), np.zeros(HORIZON * 2))
        with self.assertRaises(ValueError):
            format_dataset_frame(self.simulator, self.simulator.observe(state), np.zeros(HISTORY * 2), np.zeros((HORIZON, 3)))


if __name__ == "__main__":
    unittest.main()
