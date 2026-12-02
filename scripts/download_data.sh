#!/usr/bin/env bash
# CHB-MIT Scalp EEG 1.0.0 (Open Data Commons Attribution License). THE FULL DATASET IS ~40+ GB.
# Start with a few subjects:   bash scripts/download_data.sh chb01 chb02 chb03 chb04 chb05
# NOTE: written from PhysioNet's documented layout; I could not run it from my sandbox.
set -euo pipefail
BASE="https://physionet.org/files/chbmit/1.0.0"
OUT="$(dirname "$0")/../data/chb-mit"; mkdir -p "$OUT"; cd "$OUT"
SUBJECTS=("${@:-chb01 chb02 chb03 chb04 chb05}")
for s in ${SUBJECTS[@]}; do
  wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" "$BASE/$s/"
done
echo "downloaded: ${SUBJECTS[*]}"
