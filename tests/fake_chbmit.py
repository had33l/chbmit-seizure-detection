"""Synthetic CHB-MIT-shaped data (EDF + summary files) for TESTING THE CODE ONLY."""
from pathlib import Path
import numpy as np, pyedflib

ALL = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
       "FP2-F8", "F8-T8", "T8-P8-0", "P8-O2", "FZ-CZ", "CZ-PZ", "P7-T7", "T8-P8-1", "FT9-FT10", "FT10-T8", "T8-P8"]   # 23 labels, incl. the duplicated T8-P8
FS = 256


def eeg(rng, secs, alpha_hz, seizure=None):
    t = np.arange(int(secs * FS)) / FS
    x = np.stack([np.cumsum(rng.normal(0, 1, len(t))) * 0.02 + rng.normal(0, 8, len(t)) + 12 * np.sin(2 * np.pi * alpha_hz * t + rng.uniform(0, 6))
                  for _ in range(23)])
    x -= x.mean(1, keepdims=True)
    if seizure:
        s, e = seizure; m = (t >= s) & (t < e)
        x[:, m] += 60 * np.sin(2 * np.pi * rng.uniform(4, 7) * t[m]) * np.minimum((t[m] - s) / 5, 1)   # rhythmic, growing, large
    return x


def write_edf(path, data, labels):
    w = pyedflib.EdfWriter(str(path), len(labels), file_type=pyedflib.FILETYPE_EDFPLUS)
    w.setSignalHeaders([{"label": l, "dimension": "uV", "sample_frequency": FS, "physical_min": -2000, "physical_max": 2000,
                         "digital_min": -32768, "digital_max": 32767, "transducer": "", "prefilter": ""} for l in labels])
    w.writeSamples([np.ascontiguousarray(d) for d in data]); w.close()


def build(root, subjects=("chb01", "chb02", "chb03", "chb21"), secs=480, seed=0):
    root = Path(root); rng = np.random.default_rng(seed)
    for k, s in enumerate(subjects):
        d = root / s; d.mkdir(parents=True, exist_ok=True); lines = []
        for f in (1, 2):
            name = f"{s}_{f:02d}.edf"; sz = (200 + 20 * k, 250 + 20 * k) if f == 2 else None
            write_edf(d / name, eeg(rng, secs, 8 + k, sz), ALL)
            lines += [f"File Name: {name}", "File Start Time: 10:00:00", "File End Time: 10:08:00"]
            if sz and k % 2 == 0:
                lines += ["Number of Seizures in File: 1", f"Seizure Start Time: {sz[0]} seconds", f"Seizure End Time: {sz[1]} seconds"]
            elif sz:
                lines += ["Number of Seizures in File: 1", f"Seizure 1 Start Time: {sz[0]} seconds", f"Seizure 1 End Time: {sz[1]} seconds"]
            else:
                lines += ["Number of Seizures in File: 0"]
            lines.append("")
        (d / f"{s}-summary.txt").write_text("\n".join(lines))
    return root
