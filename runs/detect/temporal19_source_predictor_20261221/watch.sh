#!/usr/bin/env bash
set -eu
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
TZ=Asia/Shanghai date '+北京时间 %Y-%m-%d %H:%M:%S'
printf '运行目录：%s\n\n' "$BATCH"
if [[ -s "$BATCH/calibration/completed.json" && -s "$BATCH/calibration/comparison.csv" ]]; then
    printf '100轮训练、VAL排名和TEST复评全部完成\n'
elif [[ -s "$BATCH/status.tsv" ]] && tail -n 1 "$BATCH/status.tsv" | grep -q failed; then
    tail -n 1 "$BATCH/status.tsv"
elif [[ -s "$BATCH/calibration/results.csv" ]]; then
    done_epochs=$(( $(wc -l < "$BATCH/calibration/results.csv") - 1 ))
    printf '已保存 %s/100 轮，最近一轮评估：\n' "$done_epochs"
    tail -n 1 "$BATCH/calibration/results.csv"
fi
if [[ -f "$BATCH/calibration.log" ]]; then
    tail -c 5000 "$BATCH/calibration.log" | tr '\r' '\n' | sed '/^$/d' | tail -n 1
fi
