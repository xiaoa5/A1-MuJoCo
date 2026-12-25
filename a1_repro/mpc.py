"""A1 stance MPC, using the motion-imitation 0.0.2 single-rigid-body model.

The model, weights and bounds follow Google LLC's mpc_controller/mpc_osqp.cc
and torque_stance_leg_controller.py in the 0.0.2 release. This implementation
condenses the exact zero-order-hold dynamics directly into the OSQP objective.
All quantities use SI units and a horizontal frame aligned with the body yaw.
"""

from math import cos, sin

import numpy as np
import osqp
from scipy import sparse


_MASS = 108.0 / 9.8
_INV_INERTIA = np.diag(1.0 / np.array([0.068, 0.228, 0.256]))
_GRAVITY = 9.8
_HEIGHT = 0.24
_MU = 0.45
_FMIN, _FMAX = 0.1 * _MASS * _GRAVITY, 10.0 * _MASS * _GRAVITY
_POSE_WEIGHTS = np.array([5, 5, 0.2, 0, 0, 10])
_RATE_WEIGHTS = np.array([0.5, 0.5, 0.2, 0.2, 0.2, 0.1])
_ALPHA = 1e-5  # regularization added to P, where OSQP minimizes .5 f' P f + q' f

# These are prediction intervals. The caller replans every 5 ms.
_N, _DT = 10, 0.025
_T = np.arange(1, _N + 1) * _DT
_D = np.tri(_N) * _DT
_H = (_T[:, None] - _T[None, :] + 0.5 * _DT) * _D
_D2, _H2 = 2 * _D.T @ _D, 2 * _H.T @ _H


class _Workspace:
    """Keep the CSC structure and warm start for a particular stance count."""

    def __init__(self, count):
        self.width = w = 3 * count
        self.linear = np.tile(np.eye(3) / _MASS, count)
        # Column-major upper triangle, including structural zeros so an exactly
        # symmetric initial stance can be followed by an asymmetric one.
        col, row = np.tril_indices(_N * w)
        self.indices = row, col
        self.local = (row % w) * w + col % w
        self.d2 = _D2[row // w, col // w]
        self.h2 = _H2[row // w, col // w]
        self.diagonal = np.flatnonzero(row == col)
        self.solver = None
        self.retries = 0

    def solve(self, accel, pose_accel, rate_err, pose_err):
        # For a force matrix U (time x active XYZs), the perturbations in
        # velocity and pose over the horizon are D U accel' and H U pose_accel'.
        # Form just the upper triangle of the two Kronecker products.
        rates = accel.T * _RATE_WEIGHTS
        poses = pose_accel.T * _POSE_WEIGHTS
        px = self.d2 * (rates @ accel).ravel()[self.local]
        px += self.h2 * (poses @ pose_accel).ravel()[self.local]
        px[self.diagonal] += _ALPHA
        q = 2 * (_D.T @ rate_err @ rates.T + _H.T @ pose_err @ poses.T)
        q = q.ravel()
        if self.solver is None:
            blocks = self.width * _N // 3
            cone = np.array([[-1, 0, _MU], [1, 0, _MU], [0, -1, _MU],
                             [0, 1, _MU], [0, 0, 1]])
            a = sparse.kron(sparse.eye(blocks), cone, format="csc")
            lo = np.tile([0, 0, 0, 0, _FMIN], blocks)
            hi = np.tile([(1 + _MU) * _FMAX] * 4 + [_FMAX], blocks)
            p = sparse.csc_matrix((px, self.indices), shape=(q.size, q.size))
            self.solver = osqp.OSQP()
            self.bounds = (a, lo, hi)
            self.solver.setup(P=p, q=q, A=a, l=lo, u=hi, verbose=False,
                              adaptive_rho_interval=25, eps_abs=1e-5, eps_rel=1e-5,
                              warm_starting=True, polishing=False)
        else:
            self.solver.update(Px=px, q=q)
        result = self.solver.solve(raise_error=False)
        if result.info.status_val in (2, 7):
            # A contact switch can make the old scaled factorization inaccurate.
            # Rebuild from the current QP with fresh scaling and a cold start.
            self.retries += 1
            self.solver = osqp.OSQP()
            p = sparse.csc_matrix((px, self.indices), shape=(q.size, q.size))
            self.solver.setup(P=p, q=q, A=self.bounds[0], l=self.bounds[1],
                              u=self.bounds[2], verbose=False, eps_abs=1e-4,
                              eps_rel=1e-4, max_iter=16000, adaptive_rho_interval=25,
                              polishing=True)
            result = self.solver.solve(raise_error=False)
            self.solver.update_settings(eps_abs=1e-5, eps_rel=1e-5, max_iter=4000,
                                        polishing=False)
        if result.info.status_val != 1 or not np.isfinite(result.x).all():
            raise RuntimeError(f"A1 stance QP failed: {result.info.status}")
        forces = result.x[:self.width].reshape(-1, 3)
        if (np.max(np.abs(forces[:, :2]) - _MU*forces[:, 2:3]) > .15
                or np.min(forces[:, 2]) < _FMIN-.15 or np.max(forces[:, 2]) > _FMAX+.15):
            raise RuntimeError("Contact force outside admissible tolerance")
        # Remove residual bound violations within the solver's tolerance.
        forces[:, 2] = np.clip(forces[:, 2], _FMIN, _FMAX)
        limit = _MU * forces[:, 2:3]
        forces[:, :2] = np.clip(forces[:, :2], -limit, limit)
        return forces


class ConvexMPC:
    """Plan ground-on-foot forces. Use -J.T @ force for stance motor torques.

    The historical C++ loop stopped at horizon - 1 when forming the free
    trajectory. Set legacy_terminal=True to reproduce its zero final block.
    """

    def __init__(self, legacy_terminal=False):
        self.legacy_terminal = legacy_terminal
        self._workspaces = {}

    @property
    def retries(self):
        return sum(w.retries for w in self._workspaces.values())

    def solve(self, rpy, omega, velocity, height, feet, contacts, speed) -> np.ndarray:
        """Return the first set of four XYZ forces, with positive vertical support.

        feet contains foot minus trunk position (4, 3), already in the same
        horizontal yaw-aligned frame as omega and velocity. Yaw is set to zero.
        The original controller estimates height from the stance feet. Here the
        caller supplies this estimate or a measured height. Desired forward
        speed is in m/s. The current contact mask is frozen for all ten nodes.
        """
        contacts = np.asarray(contacts, dtype=bool)
        count = np.count_nonzero(contacts)
        output = np.zeros((4, 3))
        if not count:
            return output
        if count not in self._workspaces:
            self._workspaces[count] = _Workspace(count)
        work = self._workspaces[count]
        roll, pitch, _ = rpy
        cr, sr, cp, sp = cos(roll), sin(roll), cos(pitch), sin(pitch)
        rotation = np.array([[cp, sp*sr, sp*cr], [0, cr, -sr], [-sp, cp*sr, cp*cr]])
        inv_inertia = rotation @ _INV_INERTIA @ rotation.T
        to_rpy = np.array([[1 / cp, 0, 0], [0, 1, 0], [sp / cp, 0, 1]])

        # Swing forces are exactly zero, so eliminate those decision variables.
        arms = np.asarray(feet)[contacts]
        cross = np.zeros((3, work.width))
        x, y, z = arms.T
        cross[0, 1::3], cross[0, 2::3] = -z, y
        cross[1, 0::3], cross[1, 2::3] = z, -x
        cross[2, 0::3], cross[2, 1::3] = -y, x
        accel = np.vstack((inv_inertia @ cross, work.linear))
        pose_accel = accel.copy()
        pose_accel[:3] = to_rpy @ accel[:3]

        # Free motion minus the reference. Horizontal positions carry no weight.
        # Integrating the constant -g state analytically removes the 13th row.
        rate_err = np.empty((_N, 6))
        rate_err[:, :3] = omega
        rate_err[:, 3:] = velocity
        rate_err[:, 3] -= speed
        rate_err[:, 5] -= _GRAVITY * _T
        pose_err = np.zeros_like(rate_err)
        pose_err[:, :3] = (roll, pitch, 0) + _T[:, None] * (to_rpy @ omega)
        pose_err[:, 5] = height - _HEIGHT + _T * (velocity[2] - 0.5 * _GRAVITY * _T)
        if self.legacy_terminal:
            rate_err[-1] = (0, 0, 0, -speed, 0, 0)
            pose_err[-1] = (0, 0, 0, 0, 0, -_HEIGHT)
        output[contacts] = work.solve(accel, pose_accel, rate_err, pose_err)
        return output
