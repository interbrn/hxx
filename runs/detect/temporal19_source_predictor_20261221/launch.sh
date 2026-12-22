#!/usr/bin/env bash
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd /home/huangxinxin/undergraduate-github
PY=/home/huangxinxin/undergraduate/.venv/bin/python
test ! -e "$BATCH/calibration" || { echo 'calibration already exists; refuse to overwrite'; exit 2; }
test -s "$BATCH/check_v2/check_complete.json" || { echo 'verified smoke result is required'; exit 2; }
printf 'phase\tstatus\ncalibration\trunning\n' > "$BATCH/status.tsv"
set +e
"$PY" -u "$BATCH/train_predictor.py" --name calibration
rc=$?
set -e
if [[ $rc -eq 0 && -s "$BATCH/calibration/completed.json" && -s "$BATCH/calibration/comparison.csv" ]]; then
    printf 'calibration\tcomplete\n' >> "$BATCH/status.tsv"
else
    printf 'calibration\tfailed_%s\n' "$rc" >> "$BATCH/status.tsv"
    [[ "$rc" -ne 0 ]] || rc=1
fi
exit "$rc"
