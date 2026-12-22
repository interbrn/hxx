#!/usr/bin/env bash
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
name=three_four
log="$BATCH/$name.log"
csv="$BATCH/$name/results.csv"
TZ=Asia/Shanghai date '+北京时间 %Y-%m-%d %H:%M:%S'
printf '运行目录：%s\n\n===== three_four（P3＋P4）=====\n' "$BATCH"
if [ -s "$BATCH/coco_reval/$name/comparison.json" ]; then
    printf '训练及COCO复评已完成\n'
    cat "$BATCH/$name/test_metrics.json"
elif [ -s "$BATCH/status.tsv" ] && [ "$(wc -l < "$BATCH/status.tsv")" -ge 2 ]; then
    cat "$BATCH/status.tsv"
elif [ -s "$BATCH/$name/test_metrics.json" ]; then
    printf '训练完成，正在核验权重或进行COCO复评\n'
else
    epoch=0
    if [ -s "$csv" ]; then epoch=$(awk -F, 'NR>1 && $1~/^[0-9]+$/ {e=$1} END {print e+0}' "$csv"); fi
    filled=$((epoch/2))
    printf '已完成训练轮次 %3d/100 [' "$epoch"
    for ((i=0;i<50;i++)); do if ((i<filled)); then printf '█'; else printf '░'; fi; done
    printf ']\n'
    if [ -s "$log" ]; then
        tail -c 12000 "$log" | tr '\r' '\n' | sed -n '/[^[:space:]]/p' | tail -n 1
    else printf '等待训练日志生成\n'; fi
fi
