"""Check training and recovery in Colab using a cheap deterministic toy task."""
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import gymnasium as gym
import numpy as np
import torch

import a1_repro.train as trainer


class TinyA1(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, (37,), dtype=np.float32)
    action_space = gym.spaces.Box(-0.3, 0.3, (12,), dtype=np.float32)

    def __init__(self, speed):
        self.speed = speed

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n = 0
        self.fall = bool((seed or 0) % 2)
        return np.zeros(37, np.float32), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.n += 1
        fell = self.n == 3 and self.fall
        info = dict(vx=self.n, height=0.25, fell=fell)
        return np.full(37, self.n, np.float32), 1.0, fell, self.n == 3 and not fell, info


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env_patch = patch.object(trainer, "A1Env", TinyA1)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.options = dict(n_envs=1, n_steps=4, eval_episodes=2, checkpoint_steps=4)

    def test_ppo_normalization_updates_best_and_resume(self):
        with patch.object(trainer, "load_legacy") as init:
            first = trainer.train(self.root, 3, **self.options, warm_start="legacy.npz")
            init.assert_called_once()
            second = trainer.train(self.root, 8, **self.options, warm_start="ignored.npz")
            init.assert_called_once()
        self.assertEqual(first["steps"], 4)
        self.assertEqual(second["steps"], 8)
        self.assertEqual(second["best_steps"], 4)
        self.assertEqual(second["metrics"], {"return": 3, "length": 3, "mean_vx": 2, "fall_rate": 0.5})
        self.assertEqual(json.loads((self.root / "progress.json").read_text()), second)
        model, norm, meta = trainer.load_checkpoint(self.root / "latest.zip")
        self.addCleanup(norm.close)
        self.assertEqual(model.num_timesteps, meta["steps"])
        self.assertGreater(model._n_updates, 0)
        self.assertIsInstance(model.policy.features_extractor, trainer.Shared256)
        self.assertIs(model.policy_kwargs["activation_fn"], torch.nn.ReLU)
        self.assertFalse(norm.training or norm.norm_reward)
        self.assertEqual(norm.clip_obs, 20)
        self.assertAlmostEqual(norm.obs_rms.count, 10.0001)
        for name in ("best.zip", "previous.zip"):
            with ZipFile(self.root / name) as archive:
                self.assertEqual(json.loads(archive.read("metadata.json")), first)
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            trainer.train(self.root, 12, speed=2.0, **self.options)
        with self.assertRaises(FileExistsError):
            trainer.train(self.root, 12, resume=False, **self.options)

    def test_recover_previous_if_latest_is_truncated(self):
        trainer.train(self.root, 8, **self.options)
        (self.root / "latest.zip").write_bytes(b"partial")
        with self.assertWarnsRegex(UserWarning, "Corrupt checkpoint"):
            recovered = trainer.train(self.root, 8, **self.options)
        self.assertEqual([item["steps"] for item in recovered["history"]], [4, 8])
        paused = trainer.train(self.root, 12, max_seconds=0, **self.options)
        self.assertEqual(paused["steps"], 8)
        self.assertEqual(paused["status"], "paused")

    def test_sac_replay_survives_restart(self):
        for target in (4, 8):
            trainer.train(self.root, target, algo="sac", buffer_size=16, **self.options)
            with ZipFile(self.root / "latest.zip") as archive:
                replay = pickle.loads(archive.read("replay.pkl"))
                self.assertEqual(replay.size(), target)
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            trainer.train(self.root, 12, **self.options)


if __name__ == "__main__":
    unittest.main()
