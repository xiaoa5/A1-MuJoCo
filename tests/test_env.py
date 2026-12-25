"""Cross-check exc_mpc's interface and actuator semantics against MuJoCo."""

import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from a1_repro.env import A1Env, inverse_kinematics, original_reward


class A1Tests(unittest.TestCase):
    def make_env(self):
        env = A1Env()
        self.addCleanup(env.close)
        return env

    def test_inverse_kinematics_against_mujoco(self):
        env = self.make_env()
        # Asymmetric joint angles expose swaps between legs and sign mistakes.
        angles = np.array([.12, .91, -1.6, -.05, .76, -1.7,
                           -.15, 1.1, -2., .20, .83, -1.88])
        env.d.qpos[:3] = [.4, -.1, .32]
        env.d.qpos[3:7] = [np.cos(.2), 0., 0., np.sin(.2)]
        env.d.qpos[7:] = angles
        mj.mj_forward(env.m, env.d)
        np.testing.assert_allclose(inverse_kinematics(env.feet_local()), angles, atol=1e-10)
        self.assertTrue(np.isfinite(inverse_kinematics(np.full((4, 3), 5.))).all())

    def test_original_reward(self):
        zero = np.zeros(12)
        self.assertAlmostEqual(original_reward([3.6, 0, 0], np.eye(3), zero, False), .86)
        self.assertAlmostEqual(original_reward([0, 0, 0], np.eye(3), zero, True), -10.)
        rotation = np.array([[1., 0., 0.], [0., .8, -.6], [0., .6, .8]])
        action = zero.copy()
        action[3] = -.1
        # 1.6 m/s forward, 2 m/s short of goal, lateral and vertical penalties.
        reward = original_reward([1.6, -.2, .4], rotation, action, False)
        self.assertAlmostEqual(reward, 1.3 / 30 - .3 + .5 - .1)

    def test_observation_and_clock(self):
        env = self.make_env()
        obs, info = env.reset(seed=41)
        self.assertEqual(env.action_space.shape, (12,))
        self.assertEqual(env.action_space.dtype, np.float32)
        np.testing.assert_allclose(env.action_space.low, -.3)
        np.testing.assert_allclose(env.action_space.high, .3)
        self.assertEqual(obs.shape, (37,))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(info['sim_time'], 0.)
        self.assertEqual(env.d.time, 0.)
        self.assertAlmostEqual(env.m.opt.timestep, .001)
        np.testing.assert_array_equal(obs[:12], env.torque_mode)
        np.testing.assert_allclose(obs[12:24], np.clip(env.base, -20, 20), atol=1e-6)
        np.testing.assert_allclose(obs[24:27], env.d.qpos[:3], atol=1e-6)
        np.testing.assert_allclose(obs[27:30], env.d.qvel[:3], atol=1e-6)
        np.testing.assert_allclose(obs[30:34], env.d.qpos[[4, 5, 6, 3]], atol=1e-6)
        np.testing.assert_allclose(obs[34:], env.rotation @ env.d.qvel[3:6], atol=1e-6)
        obs, reward, terminated, truncated, info = env.step(np.zeros(12, np.float32))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(np.isfinite(reward))
        self.assertEqual(terminated, info['fell'])
        self.assertFalse(truncated)
        self.assertAlmostEqual(info['sim_time'], .005)
        self.assertAlmostEqual(env.d.time, .005)

    def test_residuals_at_every_physics_step(self):
        env = self.make_env()
        env.reset(seed=41)
        mode = env.torque_mode.copy()
        self.assertTrue(mode.any() and (~mode).any())
        residual = np.linspace(-.04, .04, 12)
        command = env.base + residual
        advance = mj.mj_step

        def check_step(model, data):
            # Inspect the command entering MuJoCo, before actuator saturation.
            np.testing.assert_allclose(data.ctrl[mode], command[mode], atol=1e-10)
            pd = 100 * (command - data.qpos[7:]) - np.tile([1., 2., 2.], 4) * data.qvel[6:]
            np.testing.assert_allclose(data.ctrl[~mode], pd[~mode], atol=1e-10)
            advance(model, data)

        with patch.object(mj, 'mj_step', side_effect=check_step) as calls:
            env.step(residual)
        self.assertEqual(calls.call_count, 5)

    def test_repeatable_seed_and_invalid_actions(self):
        env = self.make_env()

        def run():
            obs, _ = env.reset(seed=29)
            trace = [obs]
            for a in [0., .01, -.01]:
                obs, reward, terminated, truncated, _ = env.step(np.full(12, a))
                trace.append(np.r_[obs, reward, terminated, truncated])
            return np.concatenate(trace)

        np.testing.assert_allclose(run(), run(), atol=1e-6, rtol=1e-6)
        before = env.d.time
        for bad in [np.zeros(11), np.zeros((4, 3)), np.full(12, np.nan), np.full(12, np.inf)]:
            with self.assertRaises(ValueError):
                env.step(bad)
        self.assertEqual(before, env.d.time)

    def test_timeout_and_fall_are_distinct(self):
        env = self.make_env()
        env.reset(seed=41)
        env.count = 2500
        self.assertEqual(env.step(np.zeros(12))[2:4], (False, False))
        self.assertEqual(env.step(np.zeros(12))[2:4], (False, True))
        env.reset(seed=41)
        env.d.qpos[2] = .9
        mj.mj_forward(env.m, env.d)
        self.assertEqual(env.step(np.zeros(12))[2:4], (True, False))


if __name__ == '__main__':
    unittest.main()
