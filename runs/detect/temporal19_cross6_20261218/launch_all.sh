#!/usr/bin/env bash
# Explicitly launch all six training jobs, then re-evaluate successful runs.
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
names=(two three two_three two_three_four two_five two_four)
cd "$BATCH"
for name in "${names[@]}"; do
    [[ ! -e "$BATCH/$name" && ! -e "$BATCH/$name.log" ]] || { echo "Existing run/log: $name"; exit 2; }
done
printf 'group\tpid\n' > pids.tsv
declare -A pids
for name in "${names[@]}"; do
    bash "$BATCH/run_group.sh" "$name" train > "$BATCH/$name.log" 2>&1 &
    pids[$name]=$!
    printf '%s\t%s\n' "$name" "${pids[$name]}" >> pids.tsv
done
failed=0
printf 'group\ttrain_exit\treval_exit\n' > status.tsv
declare -A train_exit
for name in "${names[@]}"; do
    if wait "${pids[$name]}"; then train_exit[$name]=0; else train_exit[$name]=$?; failed=1; fi
done
# All training has finished. Evaluate on each designated GPU, one job per GPU at a time.
for name in "${names[@]}"; do
    if [[ "${train_exit[$name]}" != 0 ]]; then
        printf '%s\t%s\tskipped\n' "$name" "${train_exit[$name]}" >> status.tsv
        continue
    fi
    if bash "$BATCH/run_group.sh" "$name" reval > "$BATCH/coco_reval/$name.log" 2>&1; then
        printf '%s\t0\t0\n' "$name" >> status.tsv
    else
        result=$?; failed=1
        printf '%s\t0\t%s\n' "$name" "$result" >> status.tsv
    fi
done
"$PY" "$BATCH/summarize.py"
exit "$failed"
