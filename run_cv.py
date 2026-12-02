"""PATIENT-WISE cross-validation + alarm-level metrics.

  python run_cv.py                          # leave-one-patient-out
  python run_cv.py --folds 5                # 5 patient-wise folds
  python run_cv.py --compare-random-windows # also: random window split, to show how much it inflates scores
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).parent / "src"))
from annotations import subject_group
from events import score_recording, aggregate, pick_threshold

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="results")
ap.add_argument("--folds", default="loso"); ap.add_argument("--neg-ratio", type=float, default=10.0, help="training negatives per positive")
ap.add_argument("--smooth", type=int, default=3, help="causal moving-average length in windows")
ap.add_argument("--max-fa-per-hour", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compare-random-windows", action="store_true")
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)

subj = {}
for f in sorted(Path(a.cache).glob("chb*.npz")):
    z = np.load(f, allow_pickle=True); subj[f.stem] = {k: z[k] for k in ("X", "y", "t0", "fidx")}; step = float(z["step"])
groups = {}
for s in subj:
    groups.setdefault(subject_group(s), []).append(s)                  # chb21 is grouped with chb01
G = sorted(groups)
n_win = sum(len(v["y"]) for v in subj.values()); n_pos = sum(int(v["y"].sum()) for v in subj.values())
print(f"{len(subj)} cases in {len(G)} patient groups; {n_win} windows; {n_pos} positive ({100*n_pos/n_win:.2f}%).")
print(f"A model that always predicts 'no seizure' has window accuracy {100*(1-n_pos/n_win):.2f}% and finds 0 seizures.")


def cat(cases):
    return (np.vstack([subj[s]["X"] for s in cases]), np.concatenate([subj[s]["y"] for s in cases]))


def recordings(cases, model):
    """Per-recording (probabilities, labels) lists so alarms are scored within one continuous recording."""
    out = []
    for s in cases:
        v = subj[s]
        for f in np.unique(v["fidx"]):
            m = v["fidx"] == f; out.append((model.predict_proba(v["X"][m])[:, 1], v["y"][m], s))
    return out


def fit(cases, seed):
    X, y = cat(cases); rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    keep = np.concatenate([pos, rng.choice(neg, min(len(neg), int(a.neg_ratio * max(len(pos), 1))), replace=False)])
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed).fit(X[keep], y[keep])


folds = [[g] for g in G] if a.folds == "loso" else [G[i::int(a.folds)] for i in range(int(a.folds))]
rows, all_y, all_p, per_rec = [], [], [], []
for fi, test_groups in enumerate(folds):
    test_cases = [s for g in test_groups for s in groups[g]]
    train_groups = [g for g in G if g not in test_groups]
    val_groups = train_groups[::5] if len(train_groups) >= 5 else train_groups[:1]
    val_cases = [s for g in val_groups for s in groups[g]]; fit_cases = [s for g in train_groups if g not in val_groups for s in groups[g]]
    assert not (set(test_cases) & set(val_cases + fit_cases)), "a patient leaked across train/val/test"
    model = fit(fit_cases, a.seed + fi)
    thr = pick_threshold([(p, y) for p, y, _ in recordings(val_cases, model)], a.smooth, step, a.max_fa_per_hour)
    for s in test_cases:
        recs = [r for r in recordings([s], model)]
        res = [score_recording(p, y, thr, a.smooth, step) for p, y, _ in recs]; agg = aggregate(res)
        p_all, y_all = np.concatenate([r[0] for r in recs]), np.concatenate([r[1] for r in recs])
        all_p.append(p_all); all_y.append(y_all); per_rec += res
        rows.append({"case": s, "patient": subject_group(s), "threshold": thr, "seizures": agg["seizures"], "detected": agg["detected"],
                     "sensitivity": agg["sensitivity"], "false_alarms": agg["false_alarms"], "hours": agg["hours"], "fa_per_hour": agg["fa_per_hour"],
                     "median_latency_s": agg["median_latency_s"],
                     "auroc": roc_auc_score(y_all, p_all) if 0 < y_all.sum() < len(y_all) else np.nan})
    print(f"fold {fi+1}/{len(folds)} test={test_cases} thr={thr:.3f}", flush=True)

df = pd.DataFrame(rows); df.round(3).to_csv(out / "per_case_patientwise.csv", index=False)
tot = aggregate(per_rec); yy, pp = np.concatenate(all_y), np.concatenate(all_p)
summary = {"evaluation": "patient-wise", "n_patients": len(G), **tot,
           "window_auroc_pooled": roc_auc_score(yy, pp), "window_avg_precision_pooled": average_precision_score(yy, pp),
           "window_auroc_median_per_case": float(df.auroc.median()), "positive_window_share": n_pos / n_win,
           "max_fa_per_hour_target": a.max_fa_per_hour, "smooth_windows": a.smooth, "neg_ratio": a.neg_ratio}

if a.compare_random_windows:   # the leakage demonstration: ignore patients and recording time entirely
    X, y = np.vstack([v["X"] for v in subj.values()]), np.concatenate([v["y"] for v in subj.values()]); ps, ys = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y):
        rng = np.random.default_rng(a.seed); pos, neg = tr[y[tr] == 1], tr[y[tr] == 0]
        keep = np.concatenate([pos, rng.choice(neg, min(len(neg), int(a.neg_ratio * len(pos))), replace=False)])
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=a.seed).fit(X[keep], y[keep])
        ps.append(m.predict_proba(X[te])[:, 1]); ys.append(y[te])
    summary["random_window_split_auroc"] = roc_auc_score(np.concatenate(ys), np.concatenate(ps))
    summary["random_window_split_avg_precision"] = average_precision_score(np.concatenate(ys), np.concatenate(ps))
(out / "summary_patientwise.json").write_text(json.dumps(summary, indent=1, default=float))
print("\n", df.round(3).to_string(index=False)); print("\n", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()}, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); lab = df.case.tolist()
ax[0].bar(lab, df.sensitivity.fillna(0), color="#337ab7"); ax[0].set_ylim(0, 1.05); ax[0].set_title("Seizure sensitivity per held-out patient")
ax[1].bar(lab, df.fa_per_hour, color="#d9534f"); ax[1].set_title("False alarms per hour"); ax[1].axhline(a.max_fa_per_hour, ls="--", c="k", lw=1)
for x in ax: x.tick_params(axis="x", rotation=90, labelsize=7)
plt.tight_layout(); plt.savefig(out / "per_patient.png", dpi=150)
