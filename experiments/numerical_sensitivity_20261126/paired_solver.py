"""Paired tamed-Euler rollouts on the original 100-Hz observation grid."""

from time import perf_counter

import numpy as np
import torch


ORIGINAL_PATHS = 128
EXTRA_PATHS = 384


def latent_coefficients(model, inputs):
    """Use the exact coefficient computation in the archived simulator."""
    h = model.encoder(inputs.flatten(1))
    z0 = 1.5 * torch.tanh(model.initial(h))
    p0 = model.param_head(h)
    branch = model.branch(h).reshape(len(inputs), 3, 32)
    trunk = model.trunk(model.tau).reshape(model.horizon, 3, 32)
    delta = torch.einsum("bcp,tcp->btc", branch, trunk) / np.sqrt(32)
    curve = model.physical_parameters(p0[:, None, :] + model.tau[None, :, :] * delta)
    return z0, curve


def tamed_step(state, drift, dt, noise):
    return state + dt * drift / (1 + dt * torch.linalg.vector_norm(drift, dim=-1, keepdim=True)) + noise


def brownian_bridge(coarse_increment, dt, generator):
    """Split each interval into four Gaussian increments with the given total.

    Conditional on the coarse increment, the four increments have means
    coarse_increment/4 and covariance (dt/4) * (I - 11^T/4). Across coarse
    draws their covariance is (dt/4) * I. The intermediate 5-ms grid groups
    adjacent increments.
    """
    normal = torch.randn(
        (4, *coarse_increment.shape),
        device=coarse_increment.device,
        dtype=coarse_increment.dtype,
        generator=generator,
    )
    quarter_steps = (normal - normal.mean(dim=0)) * np.sqrt(dt / 4)
    quarter_steps = quarter_steps + coarse_increment.unsqueeze(0) / 4
    half_steps = (quarter_steps[0] + quarter_steps[1], quarter_steps[2] + quarter_steps[3])
    return quarter_steps, half_steps


@torch.no_grad()
def simulate_paired(model, inputs, extra_generator, bridge_generator):
    """Return normalized decoded 100-Hz force paths and timing diagnostics.

    The first 128 paths at 10 ms reproduce the frozen simulator's tensor
    shapes, draw order, arithmetic and affine decoder layout. The additional
    paths and bridge residuals use dedicated generators. Three extra blocks
    of 128 form a nested 512-path ensemble with the original block.
    """
    if extra_generator is bridge_generator:
        raise ValueError("Extra trajectories and bridge residuals require distinct generators")
    if model.horizon != 100 or abs(model.dt - .05) > 1e-9:
        raise ValueError("Expected 100 intervals at the original 50-ms coefficient cadence")
    substeps = max(1, int(np.ceil(model.dt / .01)))
    dt = model.dt / substeps
    if abs(dt - .01) > 1e-9:
        raise ValueError("Expected the original 10-ms integration step")
    begin = perf_counter()

    def now():
        # Grouped wall times describe this run. CUDA synchronization is used
        # only for CUDA runs to keep asynchronous kernels out of later groups.
        if inputs.device.type == "cuda":
            torch.cuda.synchronize(inputs.device)
        return perf_counter()

    start = now()
    z0, curve = latent_coefficients(model, inputs)
    encode_s = now() - start
    coarse = z0[:, None, :].expand(-1, ORIGINAL_PATHS, -1)
    extra = z0[:, None, :].expand(-1, EXTRA_PATHS, -1)
    half = coarse
    quarter = coarse
    coarse_original_s = coarse_extra_s = fine_paired_s = 0.
    quarter_residual = z0.new_zeros(())
    half_residual = z0.new_zeros(())
    coarse_values, extra_values, half_values, quarter_values = [], [], [], []
    for k in range(model.horizon):
        beta = curve[:, k, 0, None, None]
        frequency = curve[:, k, 1, None, None]
        sigma = curve[:, k, 2, None, None] * 1.
        for _ in range(substeps):
            start = now()
            drift = model.drift(coarse, beta, frequency)
            increment = torch.randn_like(coarse) * np.sqrt(dt)
            coarse = tamed_step(coarse, drift, dt, increment * sigma)
            coarse_values.append(coarse)
            coarse_original_s += now() - start

            start = now()
            drift = model.drift(extra, beta, frequency)
            normal = torch.randn(extra.shape, device=extra.device, dtype=extra.dtype, generator=extra_generator)
            extra = tamed_step(extra, drift, dt, normal * np.sqrt(dt) * sigma)
            extra_values.append(extra)
            coarse_extra_s += now() - start

            start = now()
            fine_increments, middle_increments = brownian_bridge(increment, dt, bridge_generator)
            quarter_residual = torch.maximum(quarter_residual, (fine_increments.sum(dim=0) - increment).abs().amax())
            half_residual = torch.maximum(half_residual, (middle_increments[0] + middle_increments[1] - increment).abs().amax())
            for d_w in middle_increments:
                half = tamed_step(half, model.drift(half, beta, frequency), dt / 2, d_w * sigma)
            for d_w in fine_increments:
                quarter = tamed_step(quarter, model.drift(quarter, beta, frequency), dt / 4, d_w * sigma)
            half_values.append(half)
            quarter_values.append(quarter)
            fine_paired_s += now() - start

    start = now()
    original = model.decoder(torch.stack(coarse_values, dim=2))
    additional = model.decoder(torch.stack(extra_values, dim=2))
    decoded = torch.cat((original, additional), dim=1)
    decoded_half = model.decoder(torch.stack(half_values, dim=2))
    decoded_quarter = model.decoder(torch.stack(quarter_values, dim=2))
    decode_s = now() - start
    max_quarter_error = float(quarter_residual)
    max_half_error = float(half_residual)
    if max(max_quarter_error, max_half_error) > 1e-6:
        raise ValueError("Refined Brownian increments do not recover the original increments")
    diagnostics = {
        "timing_s": {
            "solver_total_s": now() - begin,
            "encode_s": encode_s,
            "coarse_original128_s": coarse_original_s,
            "coarse_extra384_s": coarse_extra_s,
            "fine_paired_s": fine_paired_s,
            "decode_s": decode_s,
        },
        "max_bridge_residual": max(max_quarter_error, max_half_error),
        "bridge_sum_max_abs_error": max_quarter_error,
        "half_pair_sum_max_abs_error": max_half_error,
    }
    return decoded, decoded_half, decoded_quarter, diagnostics
