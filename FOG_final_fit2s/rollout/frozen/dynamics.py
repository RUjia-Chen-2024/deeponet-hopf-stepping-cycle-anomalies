"""DeepONet initial-state and coefficient evaluation shared by every rollout."""
import torch
import numpy as np


def coefficients(model, inputs):
    h = model.encoder(inputs.flatten(1))
    z0 = 1.5 * torch.tanh(model.initial(h))
    p0 = model.param_head(h)
    branch = model.branch(h).reshape(len(inputs), 3, 32)
    trunk = model.trunk(model.tau).reshape(model.horizon, 3, 32)
    delta = torch.einsum('bcp,tcp->btc', branch, trunk) / np.sqrt(32)
    curve = model.physical_parameters(p0[:, None, :] + model.tau[None, :, :] * delta)
    return z0, curve
