"""Convert only trusted personal SB3 1.0 archives. No imports from the old Gym."""
import io
import json
import pickle
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn.functional import linear


class _Record:
    pass


class _Stats(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {
            ('stable_baselines3.common.vec_env.vec_normalize','VecNormalize'),
            ('stable_baselines3.common.running_mean_std','RunningMeanStd'),
            ('gym.spaces.box','Box'),
        }:
            return _Record
        if module == 'numpy' and name in ('ndarray','dtype'):
            return getattr(np, name)
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name in ('scalar','_reconstruct'):
            from numpy.core import multiarray
            return getattr(multiarray, name)
        raise pickle.UnpicklingError(f'Unexpected global {module}.{name}')


def convert(weights, stats, output):
    """Extract tensor values and obs_rms, independently calculate probe outputs."""
    with zipfile.ZipFile(io.BytesIO(Path(weights).read_bytes())) as z:
        cfg = json.loads(z.read('data'))
        if z.read('_stable_baselines3_version').strip() != b'1.0':
            raise ValueError('Expected Stable-Baselines3 1.0')
        kwargs = cfg['policy_kwargs']
        if kwargs.get('net_arch') != [256,256,dict(pi=[256],vf=[256])] or 'ReLU' not in str(kwargs.get('activation_fn')):
            raise ValueError('Unsupported 2021 policy')
        sd = torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    stats = _Stats(io.BytesIO(Path(stats).read_bytes())).load()
    rms = stats.obs_rms
    assert stats.norm_obs and not stats.norm_reward and rms.mean.shape == (37,)
    probe = np.random.default_rng(2021).normal(rms.mean, np.sqrt(rms.var), size=(16,37)).astype('f')
    norm = (probe-rms.mean)/np.sqrt(rms.var+stats.epsilon)
    x = torch.as_tensor(np.clip(norm,-stats.clip_obs,stats.clip_obs),dtype=torch.float32)

    def fc(name, x):
        return linear(x, sd[name+'.weight'], sd[name+'.bias'])

    with torch.no_grad():
        for i in (0,2):
            x = fc(f'mlp_extractor.shared_net.{i}',x).relu()
        mu = fc('action_net',fc('mlp_extractor.policy_net.0',x).relu())
        value = fc('value_net',fc('mlp_extractor.value_net.0',x).relu())
    arrays = {name:weight.detach().numpy() for name,weight in sd.items()}
    np.savez_compressed(output, **arrays, obs_mean=rms.mean, obs_var=rms.var, obs_count=rms.count,
                        clip_obs=stats.clip_obs, epsilon=stats.epsilon,
                        probe=probe, mu=mu.numpy(), value=value.numpy())
    return {'steps':cfg['num_timesteps'],'obs_count':float(rms.count),'tensors':len(arrays)}
