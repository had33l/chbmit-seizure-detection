"""Windowing and labelling. A window is positive if it OVERLAPS any annotated seizure."""
import numpy as np


def make_windows(data, fs, win_s=4.0, step_s=4.0):
    """data (channels, n) -> windows (n_win, channels, win), start times in seconds."""
    w, s = int(win_s * fs), int(step_s * fs)
    starts = np.arange(0, data.shape[1] - w + 1, s)
    idx = starts[:, None] + np.arange(w)[None, :]
    return data[:, idx].transpose(1, 0, 2), starts / fs


def label_windows(t0, win_s, seizures):
    y = np.zeros(len(t0), dtype=np.uint8)
    for s, e in seizures:
        y[(t0 < e) & (t0 + win_s > s)] = 1        # overlap test
    return y
