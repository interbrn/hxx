#!/usr/bin/env bash
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
test -s "$BATCH/preflight.json"
test ! -e "$BATCH/C_oldgeom" && test ! -e "$BATCH/P2_oldgeom"
test ! -e "$BATCH/status.tsv"
printf 'group\ttrain_exit\treval_exit\n' > "$BATCH/status.tsv"
printf 'group\tworker_pid\n' > "$BATCH/pids.tsv"
worker() {
    local group=$1 tr rv
    set +e
    bash "$BATCH/run_group.sh" "$group" train > "$BATCH/$group.log" 2>&1
    tr=$?
    rv=125
    if [[ "$tr" -eq 0 ]]; then
        bash "$BATCH/run_group.sh" "$group" reval > "$BATCH/coco_reval/$group.log" 2>&1
        rv=$?
    fi
    printf '%s\t%s\t%s\n' "$group" "$tr" "$rv" >> "$BATCH/status.tsv"
    [[ "$tr" -eq 0 && "$rv" -eq 0 ]]
}
worker C_oldgeom & a=$!
printf 'C_oldgeom\t%s\n' "$a" >> "$BATCH/pids.tsv"
worker P2_oldgeom & b=$!
printf 'P2_oldgeom\t%s\n' "$b" >> "$BATCH/pids.tsv"
set +e
wait "$a"; ra=$?
wait "$b"; rb=$?
set -e
if [[ "$ra" -eq 0 && "$rb" -eq 0 ]]; then
    "$PY" -u "$BATCH/summarize.py"
else
    exit 1
fi
