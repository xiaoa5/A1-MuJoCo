"""A1 training with restartable, self-contained checkpoints.

Run with python -m a1_repro.train --help. Only load trusted checkpoints
because SB3 models, replay buffers and VecNormalize use pickle.
"""
import argparse
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import warnings
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from .env import A1Env
from .policy import Shared256, load_legacy


def _envs(speed, count):
    make_env = partial(A1Env, speed=speed)
    return (SubprocVecEnv if count > 1 else DummyVecEnv)([make_env] * count)


def evaluate(model, norm, speed=3.6, episodes=5, seed=10041):
    """Evaluate on the same initial conditions without updating training statistics."""
    env = A1Env(speed=speed)
    scores, lengths, falls = [], [], []
    vx_sum = 0.0
    try:
        for i in range(episodes):
            obs, _ = env.reset(seed=seed + i)
            score, length = 0.0, 0
            while True:
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                score += float(reward)
                length += 1
                vx_sum += float(info["vx"])
                if terminated or truncated:
                    scores.append(score)
                    lengths.append(length)
                    falls.append(bool(info["fell"]))
                    break
    finally:
        env.close()
    return {"return": sum(scores) / episodes, "length": sum(lengths) / episodes,
            "mean_vx": vx_sum / sum(lengths), "fall_rate": sum(falls) / episodes}


def _drive_io(operation, *args):
    """Retry a disconnected Colab Drive mount once from the notebook process."""
    try:
        return operation(*args)
    except OSError as exc:
        if exc.errno != 107:
            raise
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
        return operation(*args)


def _publish(local, dest, backup=None):
    # Copy sequentially to a sibling first. Never rename across filesystems.
    pending = dest.with_name(dest.name + ".tmp")
    shutil.copyfile(local, pending)
    if backup is not None and dest.exists():
        dest.replace(backup)
    pending.replace(dest)


def _save(root, model, norm, meta, rotate):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        model.save(work / "model.zip")
        norm.save(work / "vecnormalize.pkl")
        if isinstance(model, SAC):
            model.save_replay_buffer(work / "replay.pkl")
        record = work / "metadata.json"
        record.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
        bundle = work / "snapshot.zip"
        with ZipFile(bundle, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            for name in ("model.zip", "vecnormalize.pkl", "metadata.json", "replay.pkl"):
                if (work / name).exists():
                    archive.write(work / name, name)
        latest = root / "latest.zip"
        _drive_io(_publish, bundle, latest, root / "previous.zip" if rotate else None)
        if meta["steps"] == meta["best_steps"]:
            _drive_io(_publish, bundle, root / "best.zip")
        _drive_io(_publish, record, root / "progress.json")


def _load(path, device, expected):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        local = work / "snapshot.zip"
        _drive_io(shutil.copyfile, path, local)
        with ZipFile(local) as archive:
            meta = json.loads(archive.read("metadata.json"))
            cfg = meta["config"]
            if expected is not None and cfg != expected:
                raise ValueError(f"Checkpoint config mismatch: {cfg} != {expected}")
            cls = {"ppo": PPO, "sac": SAC}[cfg["algo"]]
            archive.extract("model.zip", work)
            archive.extract("vecnormalize.pkl", work)
            if cls is SAC and expected is not None:
                archive.extract("replay.pkl", work)
        env = _envs(cfg["speed"], cfg["n_envs"] if expected is not None else 1)
        try:
            norm = VecNormalize.load(work / "vecnormalize.pkl", env)
            norm.training = expected is not None
            model = cls.load(work / "model.zip", env=norm, device=device)
            if model.num_timesteps != meta["steps"]:
                raise ValueError("Inconsistent checkpoint step count")
            if cls is SAC and expected is not None:
                model.load_replay_buffer(work / "replay.pkl")
            return model, norm, meta
        except BaseException:
            env.close()
            raise


def load_checkpoint(path, device="cpu"):
    """Load a trusted archive for inference. Close the returned norm when done."""
    return _load(Path(path), device, None)


def _new(cfg, device, warm_start):
    norm = VecNormalize(_envs(cfg["speed"], cfg["n_envs"]), norm_reward=False, clip_obs=20)
    kwargs = dict(policy="MlpPolicy", env=norm, seed=cfg["seed"], device=device)
    try:
        if cfg["algo"] == "ppo":
            size = cfg["n_steps"] * cfg["n_envs"]
            batch = next((b for b in range(min(64, size), 1, -1) if size % b == 0), size)
            model = PPO(**kwargs, n_steps=cfg["n_steps"], batch_size=batch, policy_kwargs=dict(
                features_extractor_class=Shared256, share_features_extractor=True,
                net_arch=dict(pi=[256], vf=[256]), activation_fn=torch.nn.ReLU))
            if warm_start is not None:
                load_legacy(model, norm, warm_start)
        else:
            if warm_start is not None:
                raise ValueError("Legacy weights require PPO")
            model = SAC(**kwargs, buffer_size=cfg["buffer_size"], gradient_steps=-1)
        return model, norm, dict(config=cfg, steps=0, history=[], best_return=None,
                                 warm_start=Path(warm_start).name if warm_start else None)
    except BaseException:
        norm.close()
        raise


def train(output_dir, total_steps, speed=3.6, n_envs=4, seed=41, algo="ppo", resume=True,
          *, n_steps=2048, eval_episodes=5, checkpoint_steps=50000, max_seconds=None,
          device="cpu", buffer_size=100000, warm_start=None):
    """Train to a cumulative target, rounded up to a complete PPO rollout or SAC vector step.

    max_seconds is a soft session budget checked between updates. Restarts
    restore weights, optimizer, normalization and SAC replay, with fresh episodes.
    Use a separate directory for each experiment.
    """
    start = time.monotonic()
    if algo not in ("ppo", "sac") or min(n_steps, total_steps, n_envs, checkpoint_steps,
                                          eval_episodes, buffer_size) < 1:
        raise ValueError("Expected ppo/sac and positive counts")
    if algo == "ppo" and n_envs * n_steps < 2:
        raise ValueError("PPO needs at least two transitions per rollout")
    if not math.isfinite(speed) or (max_seconds is not None and not 0 <= max_seconds < math.inf):
        raise ValueError("Invalid speed or session budget")
    cfg = dict(schema=1, algo=algo, speed=speed, n_envs=n_envs, seed=seed,
               eval_episodes=eval_episodes)
    if algo == "ppo":
        cfg.update(n_steps=n_steps)
    else:
        cfg.update(buffer_size=buffer_size)
    root = Path(output_dir)
    _drive_io(partial(root.mkdir, parents=True, exist_ok=True))
    latest, previous = root / "latest.zip", root / "previous.zip"
    saved = [p for p in (latest, previous, root / "best.zip", root / "progress.json")
             if _drive_io(p.exists)]
    if saved and not resume:
        raise FileExistsError("Use a new output directory or enable resume")
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    norm = None
    try:
        rotate = False
        if saved:
            for path in (latest, previous):
                if path not in saved:
                    continue
                try:
                    model, norm, meta = _load(path, device, cfg)
                    rotate = path == latest
                    break
                except BadZipFile as exc:
                    warnings.warn(f"Corrupt checkpoint {path}: {exc}")
            else:
                raise RuntimeError("No intact latest/previous checkpoint. Use a new directory.")
            model.set_random_seed((seed + model.num_timesteps) % (2**32))
        else:
            model, norm, meta = _new(cfg, device, warm_start)
        initial_steps = model.num_timesteps
        durations = []
        save_time = 0.0
        while model.num_timesteps < total_steps:
            now = time.monotonic()
            estimate = max(durations[-5:], default=0) + save_time
            stop = max_seconds is not None and now - start + estimate >= max_seconds
            if not stop:
                # learn() returns *after* the optimizer update, unlike on_rollout_end().
                remaining = min(total_steps, meta["steps"] + checkpoint_steps) - model.num_timesteps
                chunk = n_envs * n_steps if algo == "ppo" else min(128 * n_envs, remaining)
                model.learn(chunk, reset_num_timesteps=False, log_interval=None)
                durations.append(time.monotonic() - now)
            steps = model.num_timesteps
            if stop and meta["steps"] == steps:
                meta.update(status="paused", total_steps=total_steps, todo_left=total_steps - steps)
                if steps:
                    with TemporaryDirectory() as tmp:
                        progress = Path(tmp) / "progress.json"
                        progress.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                        _drive_io(_publish, progress, root / "progress.json")
                break
            if not stop and steps < min(total_steps, meta["steps"] + checkpoint_steps):
                continue
            saving = time.monotonic()
            metrics = evaluate(model, norm, speed, eval_episodes, seed + 10000)
            if meta["best_return"] is None or metrics["return"] > meta["best_return"]:
                meta.update(best_return=metrics["return"], best_steps=steps)
            elapsed = time.monotonic() - start
            remaining = max(total_steps - steps, 0)
            avg_sec = elapsed / (steps - initial_steps)
            meta.update(steps=steps, metrics=metrics, total_steps=total_steps,
                        done=steps, todo_left=remaining, elapsed_h=elapsed / 3600,
                        current=steps, avg_sec=avg_sec, eta_h=avg_sec * remaining / 3600,
                        updated=datetime.now(timezone.utc).isoformat(),
                        status="complete" if not remaining else "paused" if stop else "running")
            meta["history"].append(dict(steps=steps, **metrics))
            _save(root, model, norm, meta, rotate)
            save_time = time.monotonic() - saving
            rotate = True
            print(f"{algo} {steps}/{total_steps} {metrics}", flush=True)
            if stop:
                break
        return meta
    finally:
        if norm is not None:
            norm.close()
        torch.set_num_threads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--total-steps", type=int, required=True)
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo")
    parser.add_argument("--speed", type=float, default=3.6)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--checkpoint-steps", type=int, default=50000)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--buffer-size", type=int, default=100000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warm-start")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
