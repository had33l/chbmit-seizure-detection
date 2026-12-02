"""Per-window EEG features: relative band power, log power, line length, Hjorth mobility/complexity, kurtosis,
plus montage-robust cross-channel aggregates. Vectorised over all windows of a recording."""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def window_features(W, fs):
    """W: (n_win, channels, samples) -> (n_win, channels*10 + 4) float32."""
    n, c, _ = W.shape
    freqs, pxx = welch(W, fs=fs, nperseg=min(256, W.shape[-1]), axis=-1)        # (n, c, f)
    tot = pxx[..., (freqs >= 0.5) & (freqs <= 45)].sum(-1) + 1e-12
    rel = [pxx[..., (freqs >= lo) & (freqs < hi)].sum(-1) / tot for lo, hi in BANDS.values()]
    d1, d2 = np.diff(W, axis=-1), np.diff(W, 2, axis=-1)
    var0, var1, var2 = W.var(-1) + 1e-12, d1.var(-1) + 1e-12, d2.var(-1) + 1e-12
    mobility = np.sqrt(var1 / var0); complexity = np.sqrt(var2 / var1) / mobility
    linelen = np.abs(d1).mean(-1)
    per_ch = np.stack(rel + [np.log(tot), linelen, mobility, complexity, kurtosis(W, axis=-1)], -1)   # (n, c, 10)
    agg = np.stack([linelen.mean(1), linelen.max(1), np.log(tot).mean(1), rel[1].max(1)], -1)          # montage-robust
    return np.concatenate([per_ch.reshape(n, -1), agg], 1).astype(np.float32)


def feature_names(channels):
    base = list(BANDS) + ["logpower", "linelen", "mobility", "complexity", "kurtosis"]
    return [f"{ch}_{b}" for ch in channels for b in base] + ["linelen_mean", "linelen_max", "logpower_mean", "theta_max"]
