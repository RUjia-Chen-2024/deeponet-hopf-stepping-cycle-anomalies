"""Rebuild the cohort's fitting-scale reference from recorded forces."""
import numpy as np
from scipy.signal import find_peaks


def prepare(raw):
    t = raw[:, 0]
    if not np.isfinite(raw).all() or not np.allclose(np.diff(t), 0.01, atol=1e-7, rtol=0):
        raise ValueError("Expected a finite, uniformly sampled 100 Hz force record")
    blocks = len(t) // 5
    validation_end = int(0.65 * blocks)
    fit_end = int(0.8 * validation_end)
    stop = fit_end * 5
    fs = float(1 / np.median(np.diff(t)))
    distance = max(2, round(0.45 * 1.13 * fs))
    u = np.abs(raw[:, 1] - raw[:, 2])
    fit = u[:stop]
    coarse, _ = find_peaks(fit, distance=distance, prominence=max(0.15 * np.std(fit), 1e-8))
    if len(coarse) < 2:
        raise ValueError("Insufficient fitting peaks for this cohort protocol")
    scale = max(float(np.mean(fit[coarse])), 1e-8)
    peaks, _ = find_peaks(u / scale, distance=distance, height=0.40, prominence=0.08)
    deadline = 1.5 * 1.13
    on = t[peaks] + deadline
    off = np.r_[t[peaks[1:]], t[-1]]
    intervals = np.column_stack((on, off))[off > on + 1e-9] if len(peaks) >= 2 else np.empty((0,2))
    return fit_end, validation_end, scale, intervals


def at_risk(times, intervals):
    active = np.zeros(len(times), dtype=bool)
    for start, end in intervals:
        active |= (times >= start - 1e-9) & (times <= end + 1e-9)
    return ~active
