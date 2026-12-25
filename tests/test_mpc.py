"""Independent checks for the condensed A1 contact-force problem."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from a1_repro.mpc import ConvexMPC


FEET = np.array([[0.18, -0.13, -0.24], [0.18, 0.13, -0.24],
                 [-0.18, -0.13, -0.24], [-0.18, 0.13, -0.24]])
ZERO = np.zeros(3)


def dense_reference(rpy, omega, velocity, height, feet, speed, legacy):
    """Build the full 13-state model and roll it out via a matrix exponential."""
    n = 3 * len(feet)
    continuous = np.zeros((13 + n, 13 + n))
    continuous[:3, 6:9] = np.eye(3)
    continuous[0, 6] = 1 / np.cos(rpy[1])
    continuous[2, 6] = np.tan(rpy[1])
    continuous[3:6, 9:12] = np.eye(3)
    continuous[11, 12] = 1
    rot = Rotation.from_euler("xyz", rpy).as_matrix()
    inertia = rot @ np.diag([0.068, 0.228, 0.256]) @ rot.T
    for i, foot in enumerate(feet):
        columns = slice(13 + i * 3, 16 + i * 3)
        continuous[6:9, columns] = np.linalg.solve(inertia, np.cross(foot, np.eye(3)).T)
        continuous[9:12, columns] = np.eye(3) * (9.8 / 108)

    discretized = expm(continuous * 0.025)
    a, b = discretized[:13, :13], discretized[:13, 13:]
    state = np.r_[rpy, 0, 0, height, omega, velocity, -9.8]
    weights = np.array([5, 5, 0.2, 0, 0, 10, 0.5, 0.5, 0.2, 0.2, 0.2, 0.1, 0])
    jac = np.zeros((13, 10 * n))
    p = np.eye(10 * n) * 1e-5
    q = np.zeros(10 * n)
    for k in range(10):
        state = a @ state
        if legacy and k == 9:
            state[:] = 0
        ref = np.array([0, 0, 0, (k + 1) * 0.025 * speed, 0, 0.24,
                        0, 0, 0, speed, 0, 0, -9.8])
        jac = a @ jac
        jac[:, k * n:(k + 1) * n] = b
        p += 2 * (jac.T * weights) @ jac
        q += 2 * (jac.T * weights) @ (state - ref)
    return p, q


class TestConvexMPC(unittest.TestCase):
    def test_exact_discretization_and_terminal_convention(self):
        rpy = np.array([0.13, -0.09, 0])
        omega = np.array([0.25, -0.1, 0.3])
        velocity = np.array([0.8, 0.1, -0.05])
        contacts = np.array([True, False, False, True])
        for legacy in (False, True):
            with self.subTest(legacy=legacy), patch("a1_repro.mpc.osqp.OSQP") as solver:
                result = solver.return_value.solve.return_value
                result.info.status_val = 1
                result.x = np.tile([0.,0.,27.],20)
                ConvexMPC(legacy_terminal=legacy).solve(
                    rpy, omega, velocity, 0.225, FEET, contacts, 1.5)
                args = solver.return_value.setup.call_args.kwargs
                p, q = dense_reference(rpy, omega, velocity, 0.225, FEET[contacts],
                                       1.5, legacy)
                np.testing.assert_allclose(args["P"].toarray(), np.triu(p), atol=1e-12)
                np.testing.assert_allclose(args["q"], q, atol=1e-12)

    def test_inaccurate_solve_rebuilds_and_does_not_apply_bad_forces(self):
        from types import SimpleNamespace
        mpc = ConvexMPC()
        with patch("a1_repro.mpc.osqp.OSQP") as ctor:
            retry = SimpleNamespace(info=SimpleNamespace(status_val=2), x=np.full(120,np.nan))
            solved = SimpleNamespace(info=SimpleNamespace(status_val=1), x=np.tile([0.,0.,27.],40))
            ctor.return_value.solve.side_effect = [retry, solved]
            result = mpc.solve(ZERO,ZERO,ZERO,.24,FEET,[True]*4,0)
            np.testing.assert_array_equal(result[:,2],27.)
            self.assertEqual(ctor.call_count,2)
            self.assertEqual(mpc.retries,1)

    def test_standing_and_acceleration(self):
        mpc = ConvexMPC()
        stance = [True] * 4
        force = mpc.solve(ZERO, ZERO, ZERO, 0.24, FEET, stance, 0)
        np.testing.assert_allclose(force[:, :2], 0, atol=1e-4)
        np.testing.assert_allclose(force[:, 2], 108 / 4, atol=1.5)
        for speed in (0.5, -0.5):
            force = mpc.solve(ZERO, ZERO, ZERO, 0.24, FEET, stance, speed)
            self.assertGreater(speed * force[:, 0].sum(), 0)

    def test_changing_contacts_and_friction(self):
        mpc = ConvexMPC(legacy_terminal=True)
        for mask in range(16):
            contacts = (mask & (1 << np.arange(4))) != 0
            force = mpc.solve(ZERO, ZERO, ZERO, 0.24, FEET, contacts, 3.6)
            self.assertEqual(force.shape, (4, 3))
            self.assertTrue(np.isfinite(force).all())
            self.assertTrue((force[~contacts] == 0).all())
            self.assertTrue((force[contacts, 2] >= 10.8 - 1e-7).all())
            self.assertTrue((force[contacts, 2] <= 1080 + 1e-7).all())
            self.assertTrue((np.abs(force[:, :2]) <= 0.45 * force[:, 2:] + 1e-7).all())


if __name__ == "__main__":
    unittest.main()
