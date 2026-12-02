"""Alarm-level evaluation. Window accuracy is meaningless when seizures are <1% of the time; clinicians care about
(1) how many seizures are caught and (2) how many false alarms per hour."""
import numpy as np


def smooth(p, k):
    """Causal moving average over the last k windows (a real detector can't look ahead)."""
    if k <= 1:
        return p
    c = np.cumsum(np.insert(p, 0, 0.0)); out = np.empty_like(p, dtype=float)
    for i in range(len(p)):
        lo = max(0, i - k + 1); out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def runs(mask):
    """Boolean array -> list of (start, end_exclusive) index runs of True."""
    m = np.concatenate([[0], mask.astype(int), [0]]); d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def score_recording(p, y, thr, k=3, step_s=4.0):
    """One recording. Returns dict(seizures, detected, false_alarms, nonseizure_hours, latencies_s)."""
    al = runs(smooth(p, k) >= thr); sz = runs(y == 1)
    detected, lat = 0, []
    for s, e in sz:
        hit = [a for a in al if a[0] < e and a[1] > s]
        if hit:
            detected += 1; lat.append((max(min(a[0] for a in hit), s) - s) * step_s)
    fa = sum(1 for a in al if not any(a[0] < e and a[1] > s for s, e in sz))
    return {"seizures": len(sz), "detected": detected, "false_alarms": fa,
            "nonseizure_hours": (len(y) - int(y.sum())) * step_s / 3600, "latencies_s": lat}


def aggregate(results):
    sz = sum(r["seizures"] for r in results); det = sum(r["detected"] for r in results)
    fa = sum(r["false_alarms"] for r in results); hrs = sum(r["nonseizure_hours"] for r in results)
    lat = [x for r in results for x in r["latencies_s"]]
    return {"seizures": sz, "detected": det, "sensitivity": det / sz if sz else np.nan,
            "false_alarms": fa, "hours": hrs, "fa_per_hour": fa / hrs if hrs else np.nan,
            "median_latency_s": float(np.median(lat)) if lat else np.nan}


def pick_threshold(recordings, k, step_s, max_fa_per_hour):
    """On VALIDATION recordings: the threshold with the highest seizure sensitivity whose false-alarm rate is
    <= max_fa_per_hour (ties -> fewer false alarms). If none qualifies, the one with the lowest false-alarm rate."""
    allp = np.concatenate([smooth(p, k) for p, _ in recordings])
    grid = np.unique(np.quantile(allp, 1 - np.geomspace(1e-4, 0.3, 80)))
    best, fallback = None, None
    for t in grid:
        a = aggregate([score_recording(p, y, t, k, step_s) for p, y in recordings])
        key = (a["sensitivity"] if a["sensitivity"] == a["sensitivity"] else 0, -a["fa_per_hour"])
        if a["fa_per_hour"] <= max_fa_per_hour and (best is None or key > best[0]):
            best = (key, t)
        if fallback is None or a["fa_per_hour"] < fallback[0]:
            fallback = (a["fa_per_hour"], t)
    return float(best[1] if best else fallback[1])
