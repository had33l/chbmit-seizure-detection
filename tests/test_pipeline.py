import json, subprocess, sys
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from fake_chbmit import build
from annotations import parse_summary, subject_group
from edf import read_eeg, CHANNELS
from windows import make_windows, label_windows
from features import window_features, feature_names
from events import smooth, runs, score_recording, pick_threshold


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return build(tmp_path_factory.mktemp("chb"))


def test_summary_parsing_both_layouts():
    txt = ("File Name: a.edf\nNumber of Seizures in File: 1\nSeizure Start Time: 2996 seconds\nSeizure End Time: 3036 seconds\n\n"
           "File Name: b.edf\nNumber of Seizures in File: 2\nSeizure 1 Start Time: 10 seconds\nSeizure 1 End Time: 20 seconds\n"
           "Seizure 2 Start Time: 50 seconds\nSeizure 2 End Time: 70 seconds\n\nFile Name: c.edf\nNumber of Seizures in File: 0\n")
    assert parse_summary(txt) == {"a.edf": [(2996, 3036)], "b.edf": [(10, 20), (50, 70)], "c.edf": []}


def test_same_patient_cases_share_a_group():
    assert subject_group("chb21") == subject_group("chb01") == "chb01" and subject_group("chb05") == "chb05"


def test_edf_reading_picks_18_standard_channels_and_handles_duplicate_label(data):
    d, fs = read_eeg(data / "chb01" / "chb01_01.edf")
    assert d.shape == (18, 480 * 256) and fs == 256 and len(CHANNELS) == 18


def test_window_labels_use_overlap():
    t0 = np.arange(0, 20, 4.0)                                  # windows [0,4) [4,8) [8,12) [12,16) [16,20)
    assert list(label_windows(t0, 4.0, [(9, 13)])) == [0, 0, 1, 1, 0]
    assert list(label_windows(t0, 4.0, [(8, 12)])) == [0, 0, 1, 0, 0]       # touching boundary is not overlap


def test_window_shapes_and_feature_vector_length():
    W, t0 = make_windows(np.random.default_rng(0).normal(size=(18, 256 * 40)), 256, 4, 4)
    assert W.shape == (10, 18, 1024) and len(t0) == 10
    assert window_features(W, 256).shape == (10, len(feature_names(CHANNELS)))


def test_event_metrics():
    y = np.zeros(100, dtype=int); y[40:50] = 1
    p = np.zeros(100); p[42:48] = 0.9; p[80:83] = 0.9                       # one hit, one false alarm
    r = score_recording(p, y, 0.5, k=1, step_s=4.0)
    assert (r["seizures"], r["detected"], r["false_alarms"]) == (1, 1, 1)
    assert r["nonseizure_hours"] == pytest.approx(90 * 4 / 3600) and r["latencies_s"] == [8.0]
    assert score_recording(np.zeros(100), y, 0.5, 1)["detected"] == 0       # "always no seizure": 90% accuracy, 0 seizures found
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert smooth(np.array([0., 0, 3, 0]), 3)[2] == 1.0                      # causal: only looks backwards


def test_threshold_respects_false_alarm_budget():
    rng = np.random.default_rng(0); y = np.zeros(900, int); y[400:420] = 1
    p = rng.random(900) * 0.5; p[400:420] += 0.45
    t = pick_threshold([(p, y)], 1, 4.0, max_fa_per_hour=1.0)
    a = score_recording(p, y, t, 1, 4.0)
    assert a["detected"] == 1 and a["false_alarms"] / a["nonseizure_hours"] <= 1.0


def test_end_to_end_patientwise_pipeline(data, tmp_path):
    cache = tmp_path / "cache"; res = tmp_path / "res"
    subprocess.run([sys.executable, str(ROOT / "extract_features.py"), "--data", str(data), "--out", str(cache), "--jobs", "2"], check=True)
    r = subprocess.run([sys.executable, str(ROOT / "run_cv.py"), "--cache", str(cache), "--out", str(res), "--compare-random-windows"],
                       check=True, capture_output=True, text=True)
    assert "4 cases in 3 patient groups" in r.stdout, "chb21 must be grouped with chb01"
    s = json.load(open(res / "summary_patientwise.json"))
    assert s["window_auroc_pooled"] > 0.8 and s["seizures"] == 4 and s["detected"] >= 3, s
    assert "random_window_split_auroc" in s
