#!/usr/bin/env bash
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=/home/huangxinxin/undergraduate-github
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
DATA=/mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M
COCO=/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt
name=${1:?group name required}
mode=${2:-train}
case "$name" in two_fixed) stages=(p2);; two_five_fixed) stages=(p2 p5);; two_four_fixed) stages=(p2 p4);; *) echo "Unknown group: $name"; exit 2;; esac
cd "$REPO"
args=(--profile server_full --experiment temporal_cross_all
      --data "$BATCH/inputs/$name.yaml" --model "$BATCH/inputs/yolov8n_dual_${name}_ratio2.yaml"
      --data-root "$DATA" --imgsz 480 640 --name "$name" --project "$BATCH"
      --device '' --epochs 100 --batch 16 --nbs 64 --workers 4 --seed 0
      --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005
      --warmup-epochs 3 --warmup-momentum 0.8 --warmup-bias-lr 0
      --cos-lr --cls 0.5 --no-aux --save-period 1 --test-after-train --coco-weights "$COCO")
if [[ "$mode" == check ]]; then
    CUDA_VISIBLE_DEVICES='' "$PY" train.py "${args[@]}" --dry-run
    exit
fi
uuid=$(awk -F '\t' -v n="$name" '$1==n {print $3}' "$BATCH/gpu_map.tsv")
test -n "$uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
if [[ "$mode" == train ]]; then
    # Refuse to silently auto-increment an existing run name.
    test ! -e "$BATCH/$name" || { echo "Run already exists: $name"; exit 2; }
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/inputs/yolov8n_dual_${name}_ratio2.yaml" --expected "${stages[@]}" --out "$BATCH/inputs/$name.layout.json" --forward
    export EXPECTED_CROSS_LAYOUT="${stages[*]}"
    "$PY" -u "$BATCH/train_checked.py" "${args[@]}"
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/$name/weights/best.pt" --expected "${stages[@]}" --out "$BATCH/$name/layout_best.json" --forward
elif [[ "$mode" == reval ]]; then
    test -f "$BATCH/$name/weights/best.pt" && test -f "$BATCH/$name/test_metrics.json" && test -f "$BATCH/$name/layout_best.json"
    exec "$PY" -u "$BATCH/coco_reval/reval.py" --repo "$REPO" --run "$BATCH/$name" --device '' --out "$BATCH/coco_reval/$name"
else
    echo "Unknown mode: $mode"; exit 2
fi
