"""Numerical checks for the original A1 gait in exc_mpc.ipynb."""

import unittest

import numpy as np

from a1_repro.gait import GaitController


class GaitTests(unittest.TestCase):
    def setUp(self):
        self.feet = np.array([[0.17, -0.14, -0.24], [0.17, 0.14, -0.24],
                              [-0.17, -0.14, -0.24], [-0.17, 0.14, -0.24]])
        self.gait = GaitController()
        self.gait.reset(self.feet)

    def tick(self, t, touching=(False, True, True, False), **kw):
        return self.gait.update(t, self.feet, touching, np.zeros(3), 3.6, **kw)

    def test_schedule_and_liftoff(self):
        for t, expected in [(0, [0, 1, 1, 0]), (0.05, [0, 1, 0, 1]),
                            (0.1, [1, 0, 0, 1]), (0.15, [1, 0, 1, 1]),
                            (0.2, [1, 1, 1, 0]), (0.25, [0, 1, 1, 0])]:
            self.feet[:, 0] += 0.01
            stance, targets, _ = self.tick(t, expected)
            np.testing.assert_array_equal(stance, expected)
            np.testing.assert_array_equal(targets[stance], self.feet[stance])
        np.testing.assert_allclose(targets[0], self.feet[0])

    def test_raibert_mid_swing(self):
        # Halfway in time the FR foot has covered 80% of horizontal travel.
        _, targets, _ = self.tick(0.05, [False, True, False, True])
        np.testing.assert_allclose(targets[0], [0.17 - 0.8 * 0.05 * 3.6, -0.14, -0.1648])
        self.gait.reset(self.feet)
        _, targets_yaw, _ = self.tick(0.05, [False, True, False, True], yaw_rate=1.0)
        np.testing.assert_allclose(targets_yaw[0] - targets[0], [0.0112, 0.0136, 0])

    def test_contacts_do_not_override_planned_stance(self):
        contact = [True, False, True, True]
        stance, targets, _ = self.tick(0, contact)
        np.testing.assert_array_equal(stance, [0, 1, 1, 0])
        np.testing.assert_array_equal(self.gait.lost_contact, [0, 1, 0, 0])
        np.testing.assert_array_equal(self.gait.no_swing_target, [0, 0, 0, 1])
        np.testing.assert_array_equal(targets, self.feet)
        _, previous, _ = self.tick(0.005, contact)
        self.assertFalse(self.gait.early_contact[0])
        _, targets, _ = self.tick(0.015, contact)
        self.assertTrue(self.gait.early_contact[0])
        np.testing.assert_array_equal(targets[0], previous[0])
        self.tick(0.020, [False] * 4)
        self.assertFalse(self.gait.no_swing_target.any())

    def test_world_velocity_filter_and_reset(self):
        quarter_turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        for i in range(20):
            _, _, v = self.gait.update(0.005 * i, self.feet, [True] * 4, [1, 0, 0], 0)
            np.testing.assert_allclose(v, [(i + 1) / 20, 0, 0])
        _, _, v = self.gait.update(0.1, self.feet, [True] * 4, [1, 0, 0], 0,
                                   body_to_world=quarter_turn)
        np.testing.assert_allclose(v, [0.05, -0.95, 0])
        self.gait.reset(self.feet)
        np.testing.assert_array_equal(self.tick(0)[2], np.zeros(3))


if __name__ == "__main__":
    unittest.main()
