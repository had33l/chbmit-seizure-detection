"""Read a CHB-MIT .edf into a (18, samples) array of the standard bipolar montage."""
import numpy as np
import pyedflib
from scipy.signal import butter, sosfiltfilt

FS = 256
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
            "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]


def _norm(label):
    l = label.upper().strip()
    return l[:-2] if l.endswith(("-0", "-1")) and l[:-2] in CHANNELS else l    # some files list T8-P8 twice as T8-P8-0/-1


def read_eeg(path, filter_band=(0.5, 45.0)):
    """Returns (data[18, n] in uV, fs) or None if the file lacks any of the 18 standard channels / has another rate.
    The whole recording is band-passed (zero-phase) before windowing: fine for offline research, not for real-time use."""
    f = pyedflib.EdfReader(str(path))
    try:
        idx = {}
        for i, lab in enumerate(f.getSignalLabels()):
            idx.setdefault(_norm(lab), i)                                        # first occurrence wins
        if not all(c in idx for c in CHANNELS):
            return None
        if any(int(round(f.getSampleFrequency(idx[c]))) != FS for c in CHANNELS):
            return None
        data = np.stack([f.readSignal(idx[c]) for c in CHANNELS]).astype(np.float64)
    finally:
        f.close()
    sos = butter(4, filter_band, btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, data, axis=1), FS
