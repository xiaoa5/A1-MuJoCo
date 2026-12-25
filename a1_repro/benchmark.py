"""Run paired trials with identical starting conditions for every policy."""
import json
from pathlib import Path
import time

import numpy as np
from .env import A1Env, DT


def trials(model=None, norm=None, speed=3.6, episodes=5, seed=10041, video=None):
    if (model is None) != (norm is None):
        raise ValueError('Provide the saved observation moments with the policy')
    results = []
    env = A1Env(speed, render_mode='rgb_array' if video else None)
    frames = []
    start = time.monotonic()
    try:
        for i in range(episodes):
            obs,_ = env.reset(seed=seed+i)
            total, steps, vx_sum, err = 0., 0, 0., 0.
            while True:
                if i == 0 and video and steps % 2 == 0:
                    frames.append(env.render())
                act = np.zeros(12) if model is None else model.predict(
                    norm.normalize_obs(obs), deterministic=True)[0]
                obs, r, fell, timeout, info = env.step(act)
                total += r
                steps += 1
                vx_sum += info['vx']
                err += abs(info['vx']-speed)
                if fell or timeout:
                    results.append(dict(seed=seed+i, length=steps, seconds=steps*DT,
                                        score=total, fell=fell, vx=vx_sum/steps,
                                        speed_mae=err/steps, qp_retries=info['qp_retries']))
                    break
    finally:
        env.close()
    if video:
        import imageio.v2 as iio
        iio.mimsave(str(video),frames,fps=100,macro_block_size=8)
    means = {k:float(np.mean([row[k] for row in results]))
             for k in ('length','seconds','score','fell','vx','speed_mae')}
    return dict(speed=speed, means=means, episodes=results, wall_s=time.monotonic()-start)
