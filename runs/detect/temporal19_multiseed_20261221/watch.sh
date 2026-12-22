#!/usr/bin/env bash
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
TZ=Asia/Shanghai date '+北京时间 %Y-%m-%d %H:%M:%S'
printf '运行目录：%s\n' "$BATCH"
for family in C E two_three_five four; do
    for seed in 1 2; do
        name="${family}_s${seed}"
        log="$BATCH/$name.log"
        csv="$BATCH/$name/results.csv"
        printf '\n===== %s =====\n' "$name"
        if [ -s "$BATCH/coco_reval/$name/comparison.json" ]; then
            printf '训练及COCO复评已完成；'
            awk -F, 'NR>1{if($11+0>max){max=$11;ep=$1}}END{printf "最佳VAL AP %.2f%%（第%s轮）\n",max*100,ep}' "$csv"
        elif [ -f "$BATCH/status.tsv" ] && awk -F '\t' -v n="$name" '$1==n && ($2!=0 || $3!=0){found=1}END{exit !found}' "$BATCH/status.tsv"; then
            awk -F '\t' -v n="$name" '$1==n{printf "阶段失败 train=%s reval=%s，查看日志\n",$2,$3}' "$BATCH/status.tsv"
        elif [ -s "$BATCH/$name/test_metrics.json" ]; then
            printf '训练与TEST完成，正在核验权重或COCO复评\n'
        elif [ -s "$log" ]; then
            epoch=0
            if [ -s "$csv" ]; then epoch=$(awk -F, 'NR>1 && $1~/^[0-9]+$/ {e=$1}END {print e+0}' "$csv");fi
            printf '完成 %3d/100 [' "$epoch"
            for ((i=0;i<25;i++)); do if ((i<epoch/4));then printf '█';else printf '░';fi;done
            printf '] '
            tail -c 10000 "$log" | tr '\r' '\n' | sed -n '/[^[:space:]]/p' | tail -n 1
        else
            printf '等待前一随机种子完成\n'
        fi
    done
done
