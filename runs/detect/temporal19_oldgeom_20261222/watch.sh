#!/usr/bin/env bash
set -eu
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
TZ=Asia/Shanghai date '+北京时间 %Y-%m-%d %H:%M:%S'
printf '运行目录：%s\n\n' "$BATCH"
for group in C_oldgeom P2_oldgeom; do
    printf '===== %s =====\n' "$group"
    if [[ -s "$BATCH/coco_reval/$group/comparison.json" && -s "$BATCH/$group/archive_verification.json" ]] && awk -F '\t' -v g="$group" '$1==g && $2==0 && $3==0 {ok=1} END {exit !ok}' "$BATCH/status.tsv"; then
        echo '训练及COCO复评已完成'
    elif [[ -s "$BATCH/status.tsv" ]] && awk -F '\t' -v g="$group" '$1==g && ($2!=0 || $3!=0) {bad=1} END {exit !bad}' "$BATCH/status.tsv"; then
        awk -F '\t' -v g="$group" '$1==g{printf "阶段失败：train=%s reval=%s\n",$2,$3}' "$BATCH/status.tsv"
    elif [[ -s "$BATCH/$group/test_metrics.json" ]]; then
        echo '训练及TEST完成，等待存档核验或COCO复评'
    elif [[ -s "$BATCH/$group.log" ]]; then
        tail -c 10000 "$BATCH/$group.log" | tr '\r' '\n' | sed '/^$/d' | tail -n 1
    else
        echo '等待日志生成'
    fi
    printf '\n'
done
