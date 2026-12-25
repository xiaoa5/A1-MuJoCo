"""A1 gait and swing targets for exc_mpc.ipynb (motion-imitation 0.0.2).

Leg order is FR, FL, RR, RL throughout. Feet and targets are in the body
frame. The nominal hip offsets are the values in the original a1_sim.py.
"""

import numpy as np


_STANCE_TIME = 0.15
_DUTY = 0.6
_PERIOD = _STANCE_TIME / _DUTY
_SWING_TIME = _PERIOD - _STANCE_TIME
_INITIAL_STANCE = np.array([False, True, True, False])
_INITIAL_RATIO = np.where(_INITIAL_STANCE, _DUTY, 1.0 - _DUTY)
_OFFSET = _PERIOD * np.array([0.0, 0.25, 0.5, 0.25])
_HIPS = np.array([[0.17, -0.14], [0.17, 0.14], [-0.17, -0.14], [-0.17, 0.14]])
_YAW_VELOCITY = np.column_stack((-_HIPS[:, 1], _HIPS[:, 0]))


class GaitController:
    """Call reset with measured foot positions, then update once per control tick."""

    def reset(self, feet):
        self._start = np.array(feet, dtype=float, copy=True)
        self._last_target = self._start.copy()
        self._has_target = np.zeros(4, dtype=bool)
        self._previous_stance = _INITIAL_STANCE.copy()
        self._world_velocities = np.zeros((20, 3))
        self._index = 0
        self.lost_contact = np.zeros(4, dtype=bool)
        self.early_contact = np.zeros(4, dtype=bool)
        self.no_swing_target = np.zeros(4, dtype=bool)

    def _estimate(self, velocity, body_to_world):
        # The original filter always divides by 20, including during warm-up.
        world = velocity if body_to_world is None else body_to_world @ velocity
        self._world_velocities[self._index] = world
        self._index = (self._index + 1) % len(self._world_velocities)
        mean = self._world_velocities.mean(axis=0)
        return mean if body_to_world is None else body_to_world.T @ mean

    def update(self, t, feet, touching, velocity, speed, *, yaw_rate=0.0, body_to_world=None):
        """Return planned stance mask, foot targets and filtered body velocity.

        For a rotating body supply its current 3x3 rotation and local yaw rate.
        The MPC uses planned contacts. Zero forces on lost_contact *after*
        solving. On early contact keep the last swing target, or leave PD off
        for legs flagged by no_swing_target until the first target exists.
        """
        feet = np.asarray(feet, dtype=float)
        touching = np.asarray(touching, dtype=bool)
        estimate = self._estimate(velocity, body_to_world)
        cycle = np.fmod(t + _OFFSET, _PERIOD) / _PERIOD
        first = cycle < _INITIAL_RATIO
        stance = first == _INITIAL_STANCE
        phase = np.where(first, cycle / _INITIAL_RATIO,
                         (cycle - _INITIAL_RATIO) / (1.0 - _INITIAL_RATIO))
        liftoff = self._previous_stance & ~stance
        self._start[liftoff] = feet[liftoff]
        self._previous_stance = stance.copy()
        self.lost_contact = stance & ~touching & (phase >= 0.1)
        self.early_contact = ~stance & touching & (phase >= 0.1)

        # The 0.0.2 swing controller updates its cache also on lost contact.
        # Only planned swing legs use that cache to generate a PD command.
        refresh = (~stance & ~self.early_contact) | self.lost_contact
        p = phase[refresh]
        u = np.where(p <= 0.5, 0.8 * np.sin(np.pi * p), 0.8 + 0.4 * (p - 0.5))
        start = self._start[refresh]
        v = estimate[:2] + yaw_rate * _YAW_VELOCITY[refresh]
        landing = _HIPS[refresh] + 0.5 * _SWING_TIME * v + 0.05 * (v - [speed, 0.0])
        self._last_target[refresh, :2] = start[:, :2] + u[:, None] * (landing - start[:, :2])
        z0, z1 = start[:, 2], -(0.24 - 0.01)
        midpoint = np.maximum(z0, z1) + 0.10
        # Quadratic interpolation through heights at u = 0, 0.5 and 1.
        self._last_target[refresh, 2] = (
            z0 + u * (z1 - z0) + 4.0 * u * (1.0 - u) * (midpoint - 0.5 * (z0 + z1))
        )
        self._has_target |= refresh
        self.no_swing_target = ~stance & ~self._has_target
        targets = np.where((stance | self.no_swing_target)[:, None], feet, self._last_target)
        return stance, targets, estimate
