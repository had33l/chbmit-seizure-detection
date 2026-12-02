# CHB-MIT Scalp EEG: Patient-Wise Seizure Detection

Detect seizures in raw pediatric scalp EEG, evaluated by the measures that matter for an alarm-based detector: **how many seizures are detected, and how many false alarms occur per hour**, on **patients the model has never seen**.

> **Patient-wise splitting is the central evaluation rule:** complete patient groups are held out (leave-one-patient-group-out by default). Case `chb21` is the same patient as `chb01`, recorded 1.5 years later according to the dataset description, so the code groups them together. Thresholds are selected using validation patients, never the held-out test patient.

## Why accuracy is the wrong metric

Seizures are rare compared with seizure-free EEG. In the five-patient run documented below, only **508 of 277,991 windows (0.18%)** were positive. A model that always predicts "no seizure" would therefore achieve **99.82% window accuracy while detecting zero seizures**.

This project reports:

- **Seizure sensitivity:** fraction of annotated seizures with at least one alarm during the seizure.
- **False alarms per hour:** false alarm events divided by seizure-free recording hours.
- **Detection latency:** time from seizure-window onset to the first overlapping alarm.
- **Window-level ROC-AUC and average precision:** secondary metrics; they do not replace event-level evaluation.

The alarm threshold is selected on validation patients as the most sensitive threshold meeting the requested false-alarm budget (`--max-fa-per-hour`, default `1`). This is a validation target, not a guarantee that the held-out test patients will meet the same rate.

## Results

### Real CHB-MIT run: five patient groups

The following results are from the local run on cases `chb01`–`chb05`, using patient-wise leave-one-group-out evaluation and `--compare-random-windows`. This is an initial, small-subset experiment, **not a full-dataset result**.

| Evaluation | Seizures detected | Sensitivity | False alarms | False alarms / h | Median latency | Window AUROC | Window average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Patient-wise (5 held-out patient groups) | 16 / 26 | 61.54% | 1,768 | 5.734 | 20 s | 0.8547 pooled | 0.0150 pooled |
| Random-window split (leaky; comparison only) | n/a | n/a | n/a | n/a | n/a | 0.9905 | 0.7790 |

The patient-wise evaluation covered **308.314 seizure-free recording hours**. The requested validation false-alarm budget was **1 alarm/hour**, but the held-out test result was **5.734 alarms/hour**. The model therefore **did not meet the target on these test patients**. The random-window result is deliberately included only to illustrate leakage: windows from the same recordings/patients can be highly similar across random train/test partitions. It is not a valid estimate of performance on unseen patients.

### Per-case patient-wise results

| Case | Validation-selected threshold | Seizures | Detected | Sensitivity | False alarms | Seizure-free hours | False alarms / h | Median latency | Window AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chb01 | 0.876 | 7 | 1 | 14.3% | 5 | 40.423 | 0.124 | 24 s | 0.516 |
| chb02 | 0.641 | 3 | 3 | 100.0% | 136 | 35.216 | 3.862 | 4 s | 0.987 |
| chb03 | 0.784 | 7 | 3 | 42.9% | 0 | 37.883 | 0.000 | 24 s | 0.966 |
| chb04 | 0.024 | 4 | 4 | 100.0% | 843 | 155.949 | 5.406 | 40 s | 0.877 |
| chb05 | 0.925 | 5 | 5 | 100.0% | 784 | 38.843 | 20.184 | 16 s | 0.881 |

The per-case results vary substantially. In particular, `chb05` has a very high false-alarm rate, while `chb01` has low sensitivity. The aggregate sensitivity alone hides these differences, so report seizure counts and per-patient false-alarm rates alongside any overall metric.

### Interpretation

These results show that the pipeline runs on real EEG and produces event-level evaluation, but they do **not** establish clinical usefulness. The overall sensitivity is 61.54%, and the false-alarm rate is well above the requested 1/hour target. The experiment includes only five patient groups, so estimates are preliminary and may change considerably with more patients. Do not describe the model as clinically validated or ready for clinical use.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
bash scripts/download_data.sh chb01 chb02 chb03 chb04 chb05   # Start small; the full dataset is 40+ GB
python extract_features.py --data data/chb-mit --jobs 1       # Extract sequentially; cached patients are skipped
python run_cv.py --compare-random-windows                     # Patient-wise CV plus leakage comparison
pytest -q                                                     # 8 tests on synthetic EDF data
```

Leave-one-patient-group-out evaluation needs several groups to be meaningful. Five groups are enough to exercise the pipeline, but not enough for strong generalization claims. More patients and a broader range of seizure types/recording conditions are needed.

## How it works

| Step | Detail |
|---|---|
| Annotations (`src/annotations.py`) | Parse `chbXX-summary.txt`; supports both "Seizure Start Time" and "Seizure 1 Start Time" layouts. |
| EEG (`src/edf.py`) | Read with `pyedflib`; use the 18 standard bipolar channels by name (handles the duplicated `T8-P8` label); files missing channels are skipped and counted; apply a 0.5–45 Hz zero-phase band-pass filter. |
| Windows (`src/windows.py`) | 4-second windows; a window is positive if it **overlaps** an annotated seizure. |
| Features (`src/features.py`) | Per channel: relative delta/theta/alpha/beta/gamma power, log power, line length, Hjorth mobility and complexity, kurtosis; plus cross-channel aggregates. |
| Model (`run_cv.py`) | Gradient boosting; training negatives are subsampled to `--neg-ratio` per positive (default 10); testing uses **all** windows. |
| Alarms (`src/events.py`) | Causal moving average of probabilities, thresholding, and runs of above-threshold windows combined into one alarm. |

## Testing status

| Part | Status |
|---|---|
| Unit/integration tests: annotation parsing, window labelling, feature shapes, alarm/false-alarm maths, threshold budget, patient grouping, EDF reading, full pipeline | **8 tests pass** (`pytest -q`) on synthetic EDF and summary files formatted like CHB-MIT. Synthetic test results are not used as model-performance results. |
| Real EEG extraction and evaluation | **Run on five patient groups (`chb01`–`chb05`)**; see the preliminary results above. |
| Full CHB-MIT evaluation | **Not yet run.** |

## Limitations

- This is a handcrafted-feature plus gradient-boosting baseline, not a deep-learning model.
- The current five-patient experiment misses 10 of 26 seizures and produces 5.734 false alarms/hour, above the 1/hour validation target. This is a substantial limitation.
- Results from five patient groups are preliminary; per-patient estimates are especially coarse when a patient has few seizures.
- Zero-phase filtering uses future samples. Although the alarm smoother is causal, the complete preprocessing pipeline is therefore suitable for offline analysis, not a real-time deployment claim.
- Pooled window AUROC mixes patients with different baselines. Per-patient event metrics and false alarms/hour are more informative for this task.
- Windows overlapping a seizure are labelled positive, so boundary windows can be noisy; pre-ictal periods are not modelled.
- The random-window split is intentionally leaky and must not be used as the headline performance result.

## What I'd do next

1. Expand the evaluation to more patient groups before drawing conclusions.
2. Investigate false alarms, especially for `chb05`, and report sensitivity versus false alarms/hour across several operating thresholds rather than only one target.
3. Add a 1D CNN on raw EEG windows and compare it with this baseline under the exact same patient-wise protocol.
4. Explore patient-specific fine-tuning using earlier seizure(s) from a patient and evaluating only on later recordings, with the temporal split made explicit.

## Citations

- Shoeb, A. H., *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*, PhD thesis, MIT (2009): CHB-MIT dataset. Cite the PhysioNet page for v1.0.0 (see its "Cite" box).
- Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation* 101(23), 2000.
