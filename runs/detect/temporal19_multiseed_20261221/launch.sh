#!/usr/bin/env bash
set -uo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
cd "$BATCH"
test -s preflight.json || exit 2
families=(C E two_three_five four)
for f in "${families[@]}"; do
    for seed in 1 2; do
        test ! -e "${f}_s${seed}" && test ! -e "${f}_s${seed}.log" || { echo "Existing run ${f}_s${seed}";exit 2; }
    done
done
printf 'group\ttrain_exit\treval_exit\n' > status.tsv
printf 'family\tworker_pid\n' > pids.tsv
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1

worker() {
    family=$1
    for seed in 1 2; do
        name="${family}_s${seed}"
        if bash "$BATCH/run_group.sh" "$name" train > "$BATCH/$name.log" 2>&1; then
            if bash "$BATCH/run_group.sh" "$name" reval > "$BATCH/coco_reval/$name.log" 2>&1; then
                printf '%s\t0\t0\n' "$name" >> "$BATCH/status.tsv"
            else
                rc=$?; printf '%s\t0\t%s\n' "$name" "$rc" >> "$BATCH/status.tsv"
            fi
        else
            rc=$?; printf '%s\t%s\tskipped\n' "$name" "$rc" >> "$BATCH/status.tsv"
        fi
    done
}
workers=()
for family in "${families[@]}"; do
    worker "$family" > "$BATCH/${family}_worker.log" 2>&1 &
    workers+=("$!")
    printf '%s\t%s\n' "$family" "$!" >> pids.tsv
done
for pid in "${workers[@]}"; do wait "$pid"; done
"$PY" "$BATCH/summarize.py"
if [ "$(awk -F '\t' 'NR>1 && $2==0 && $3==0 {n++} END {print n+0}' status.tsv)" -eq 8 ]; then
    echo 'All eight seed runs trained and re-evaluated.'
else
    echo 'Some train/reval stages failed; see status.tsv.' >&2
    exit 1
fi
