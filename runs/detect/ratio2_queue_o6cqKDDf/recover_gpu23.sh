#!/usr/bin/env bash
set -euo pipefail
export TZ=Asia/Shanghai OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

cd /home/huangxinxin/undergraduate-github
root=$1
py=/home/huangxinxin/undergraduate/.venv/bin/python

run_step() {
    local group=$1 step=$2 attempt=0 rc checkpoint uuid
    shift 2
    while true; do
        attempt=$((attempt + 1))
        last_log="$root/${queue}_g${group}_${step}_recover_${recovery_stamp}_${attempt}.log"
        printf '[%s] GPU%s 组%s %s 第%s次 | %s\n' \
            "$(date '+%F %T')" "$gpu" "$group" "$step" "$attempt" "$last_log"
        checkpoint=""
        if [[ $step == train ]]; then
            if ! checkpoint=$("$py" - "$root" "$group" <<'PY_CHECK'
from pathlib import Path
import sys
from tools.ratio2_lab.catalog import BY_NUMBER
from tools.ratio2_lab.night_queue import recent_run, completed_epochs
root=Path(sys.argv[1]); exp=BY_NUMBER[sys.argv[2]]
run=recent_run(root,exp.name)
if run is not None:
    last=run/exp.name/'weights/last.pt'
    if last.is_file() and last.stat().st_size:
        print(last)
    elif completed_epochs(run,exp.name):
        raise RuntimeError('已有轮次记录，等待可读取的last.pt后续训')
PY_CHECK
            ); then
                printf '等待可恢复的checkpoint，5分钟后重试。\n'
                sleep 300
                continue
            fi
        fi
        if [[ -n $checkpoint ]]; then
            if uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader); then
                if "$py" -u -m tools.ratio2_lab.night_resume --group "$group" \
                    --checkpoint "$checkpoint" --gpu-uuid "$uuid" >"$last_log" 2>&1; then
                    return 0
                else
                    rc=$?
                fi
            else
                rc=1
            fi
        elif "$py" -u -m tools.ratio2_lab --group "$group" --gpu "$gpu" \
            --allow-shared-gpu --output-root "$root/results" "$@" >"$last_log" 2>&1; then
            return 0
        else
            rc=$?
        fi
        printf '组%s %s退出码%s，5分钟后重试。日志：%s\n' "$group" "$step" "$rc" "$last_log"
        sleep 300
    done
}

get_checkpoint() {
    local path
    path=$(sed -n "s/^$1: //p" "$last_log" | tail -n 1)
    if [[ "$path" != "$root"/results/* || ! -s "$path" ]]; then
        printf '未找到本次任务生成的有效权重。日志：%s\n' "$last_log" >&2
        return 1
    fi
    printf '%s\n' "$path"
}

run_queue() {
    local queue=$1 gpu=$2 mode=$3 group weights split last_log
    shift 3
    for group in "$@"; do
        if grep -aqF "组${group}全部完成" "$root/$queue.log"; then
            printf '跳过已完成组%s\n' "$group"
            continue
        fi
        if [[ $mode == train ]]; then
            run_step "$group" train --train --epochs 100 || return
            weights=$(get_checkpoint 'Best') || return
            for split in val test; do
                run_step "$group" "$split" --eval --weights "$weights" --split "$split" || return
            done
        elif [[ $group == 43 ]]; then
            run_step "$group" fit --fit-score --epochs 5 || return
            weights=$(get_checkpoint 'P4 score weights') || return
            for split in val test; do
                run_step "$group" "$split" --run --score-weights "$weights" --split "$split" || return
            done
        else
            for split in val test; do
                run_step "$group" "$split" --run --split "$split" || return
            done
        fi
        printf '[%s] 组%s全部完成\n' "$(date '+%F %T')" "$group"
    done
}

recovery_stamp=$(date '+%Y%m%d_%H%M%S')
exec 9>"$root/recover_gpu23.lock"
if ! flock -n 9; then
    printf '这两条恢复队列已经在运行。\n'
    exit 1
fi
printf '恢复卡2从15开始、卡3从16开始。\n'
pids=()
run_queue train_gpu2 2 train 15 19 23 27 31 >>"$root/train_gpu2.log" 2>&1 & pids+=("$!")
run_queue train_gpu3 3 train 16 20 24 28 >>"$root/train_gpu3.log" 2>&1 & pids+=("$!")
for pid in "${pids[@]}"; do
    wait "$pid"
done
printf '卡2、卡3恢复队列全部完成。\n'
