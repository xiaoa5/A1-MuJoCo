"""Reproduce the 2021 SB3 1.0 shared MLP and restore exported numeric arrays."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class Shared256(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=256)
        self.shared_net = nn.Sequential(nn.Linear(37, 256), nn.ReLU(),
                                        nn.Linear(256, 256), nn.ReLU())

    def forward(self, obs):
        return self.shared_net(obs)


def load_legacy(model, norm, warm_start):
    """Warm start the actor, critic and observation moments, with a new optimizer."""
    state = model.policy.state_dict()
    with np.load(Path(warm_start), allow_pickle=False) as data:
        for name, dst in state.items():
            src = name
            for prefix in ('features_extractor.', 'pi_features_extractor.', 'vf_features_extractor.'):
                if name.startswith(prefix):
                    src = 'mlp_extractor.' + name[len(prefix):]
            x = data[src]
            if tuple(dst.shape) != x.shape or not np.isfinite(x).all():
                raise ValueError(f'Invalid legacy tensor {src}')
            state[name] = torch.as_tensor(x, device=dst.device, dtype=dst.dtype)
        mean, var, count = data['obs_mean'], data['obs_var'], data['obs_count'].item()
        if (mean.shape != (37,) or var.shape != (37,) or not np.isfinite(mean).all()
                or not np.isfinite(var).all() or (var < 0).any() or not (0 < count < np.inf)):
            raise ValueError('Invalid normalization statistics')
        model.policy.load_state_dict(state, strict=True)
        norm.obs_rms.mean, norm.obs_rms.var, norm.obs_rms.count = mean.copy(), var.copy(), count
        norm.clip_obs = float(data['clip_obs'].item())
        norm.epsilon = float(data['epsilon'].item())
        # Cross-check against a direct SB3 1.0 forward pass (before action clipping).
        with torch.no_grad():
            x = torch.as_tensor(norm.normalize_obs(data['probe']),device=model.device)
            mu = model.policy.get_distribution(x).distribution.mean.cpu().numpy()
            value = model.policy.predict_values(x).cpu().numpy()
        np.testing.assert_allclose(mu, data['mu'], rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(value, data['value'], rtol=2e-5, atol=2e-5)
    return count
