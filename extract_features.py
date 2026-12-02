"""Windows + features for every CHB-MIT recording, cached per subject.
python extract_features.py --data data/chb-mit [--subjects chb01 chb02] [--win 4 --step 4]"""
import argparse, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent / "src"))
from annotations import load_subject_annotations
from edf import read_eeg, CHANNELS
from windows import make_windows, label_windows
from features import window_features, feature_names

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/chb-mit"); ap.add_argument("--subjects", nargs="*"); ap.add_argument("--out", default="cache")
ap.add_argument("--win", type=float, default=4.0)
ap.add_argument("--step", type=float, default=4.0)
ap.add_argument("--jobs", type=int, default=1)
a = ap.parse_args()
root, out = Path(a.data), Path(a.out); out.mkdir(exist_ok=True)


def process(edf, seizures):
    r = read_eeg(edf)
    if r is None:
        return None
    data, fs = r
    W, t0 = make_windows(data, fs, a.win, a.step)
    return window_features(W, fs), label_windows(t0, a.win, seizures), t0


for sd in sorted(p for p in root.glob("chb*") if p.is_dir()):
    if a.subjects and sd.name not in a.subjects:
        continue
    target = out / f"{sd.name}.npz"
    if target.exists():
        print(f"{sd.name}: cached"); continue
    ann = load_subject_annotations(sd)
    edfs = sorted(sd.glob("*.edf"))
    missing = [e.name for e in edfs if e.name not in ann]
    if missing:
        print(f"WARNING {sd.name}: {len(missing)} files not in the summary file (treated as seizure-free): {missing[:3]}...")
    res = Parallel(n_jobs=a.jobs)(delayed(process)(e, ann.get(e.name, [])) for e in edfs)
    keep = [(e.name, r) for e, r in zip(edfs, res) if r is not None]
    print(f"{sd.name}: {len(keep)}/{len(edfs)} files usable; seizures: {sum(len(ann.get(n, [])) for n, _ in keep)}; "
          f"windows: {sum(len(r[1]) for _, r in keep)}; positive windows: {sum(int(r[1].sum()) for _, r in keep)}")
    if not keep:
        continue
    np.savez_compressed(target, X=np.vstack([r[0] for _, r in keep]), y=np.concatenate([r[1] for _, r in keep]),
                        t0=np.concatenate([r[2] for _, r in keep]),
                        fidx=np.concatenate([np.full(len(r[1]), i) for i, (_, r) in enumerate(keep)]),
                        files=np.array([n for n, _ in keep]), names=np.array(feature_names(CHANNELS)), win=a.win, step=a.step)
