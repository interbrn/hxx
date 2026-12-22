#!/usr/bin/env bash
# One detached job: checked training -> TEST -> weight archive verification -> COCOeval.
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
name=three_four
cd "$BATCH"
test -s preflight.json
test ! -e "$name" && test ! -e "$name.log"
printf 'group\tpid\n%s\t%s\n' "$name" "$$" > pids.tsv
printf 'group\ttrain_exit\treval_exit\n' > status.tsv
if bash "$BATCH/run_group.sh" "$name" train > "$BATCH/$name.log" 2>&1; then
    if bash "$BATCH/run_group.sh" "$name" reval > "$BATCH/coco_reval/$name.log" 2>&1; then
        "$PY" "$BATCH/summarize.py"
        printf '%s\t0\t0\n' "$name" >> status.tsv
        echo 'Training, epoch archives, TEST and COCOeval completed.'
    else
        code=$?
        printf '%s\t0\t%s\n' "$name" "$code" >> status.tsv
        exit "$code"
    fi
else
    code=$?
    printf '%s\t%s\tskipped\n' "$name" "$code" >> status.tsv
    exit "$code"
fi
