"""Tests for state encoding, Q-updates, and frozen-policy evaluation."""

import unittest

import numpy as np

from mountaincar import Encoder, evaluate, train, update


class MountainCarTests(unittest.TestCase):
    def setUp(self):
        self.encoder = Encoder(12, [-1.2, -0.07], [0.6, 0.07])

    def test_encoder_bounds(self):
        self.assertEqual(self.encoder([-1.2, -0.07]), (0, 0))
        self.assertEqual(self.encoder([0.6, 0.07]), (11, 11))
        with self.assertRaises(ValueError):
            Encoder(1, [-1.2, -0.07], [0.6, 0.07])

    def test_terminal_and_time_limit_updates(self):
        q = np.zeros((2, 2, 3))
        q[1, 1] = [2, 4, 3]
        update(q, (0, 0), 2, -1, (1, 1), True, 1, 0.5)
        self.assertEqual(q[0, 0, 2], -1)
        update(q, (0, 0), 1, -1, (1, 1), False, 1, 0.5)
        self.assertEqual(q[0, 0, 1], 1)

    def test_training_and_frozen_evaluation(self):
        q, episode, _, history = train(12, 0.99, 202, 2, 1, [30000])
        self.assertEqual(q.shape, (12, 12, 3))
        self.assertIn(episode, (1, 2))
        self.assertEqual(len(history), 2)
        before = q.copy()
        rows = evaluate(q, self.encoder, [42, 43])
        self.assertEqual(len(rows), 2)
        np.testing.assert_array_equal(q, before)


if __name__ == "__main__":
    unittest.main()
