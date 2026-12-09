"""Stage labels and the original participant bootstrap from analyze_fulltest.py."""
import numpy as np
SEED=2026
BOOT=10000
PHASES=["normal","pre","abnormal"]

def phase_labels(times, references, window):
    abnormal = np.zeros(len(times), bool)
    pre = np.zeros(len(times), bool)
    for onset, end in references:
        abnormal |= (times >= onset-1e-9) & (times <= end+1e-9)
        pre |= (times < onset-1e-9) & (times >= onset-window-1e-9)
    return np.where(abnormal, 'abnormal', np.where(pre, 'pre', 'normal'))


def ci(values, seed=SEED):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    res = values[rng.integers(0, len(values), (BOOT, len(values)))].mean(1)
    return tuple(np.quantile(res,[.025,.975]))


