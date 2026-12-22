#!/usr/bin/env bash
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=/home/huangxinxin/undergraduate-github
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
DATA=/mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M
COCO=/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt
name=${1:?group name required}
mode=${2:-train}
seed=${name##*_s}
family=${name%_s*}
[[ "$seed" == 1 || "$seed" == 2 ]] || exit 2
case "$family" in
    C) experiment=temporal_feature_up;;
    E) experiment=temporal_input_up;;
    two_three_five|four) experiment=temporal_cross_all;;
    *) echo "Unknown group $name"; exit 2;;
esac
cd "$REPO"
args=(--profile server_full --experiment "$experiment"
      --data "$BATCH/inputs/$name.yaml" --model "$BATCH/inputs/yolov8n_dual_${family}_ratio2.yaml"
      --data-root "$DATA" --imgsz 480 640 --name "$name" --project "$BATCH"
      --device '' --epochs 100 --batch 16 --nbs 64 --workers 4 --seed "$seed"
      --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005
      --warmup-epochs 3 --warmup-momentum 0.8 --warmup-bias-lr 0
      --cos-lr --cls 0.5 --no-aux --save-period 1 --test-after-train --coco-weights "$COCO")
if [[ "$mode" == check ]]; then
    CUDA_VISIBLE_DEVICES='' "$PY" train.py "${args[@]}" --dry-run
    exit
fi
uuid=$(awk -F '\t' -v n="$name" '$1==n {print $3}' "$BATCH/gpu_map.tsv")
test -n "$uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ "$mode" == train ]]; then
    test ! -e "$BATCH/$name" || { echo "Existing run: $name"; exit 2; }
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/inputs/yolov8n_dual_${family}_ratio2.yaml" --family "$family" --out "$BATCH/inputs/$name.layout.json"
    export EXPECTED_FAMILY="$family"
    "$PY" -u "$BATCH/train_checked.py" "${args[@]}"
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/$name/weights/best.pt" --family "$family" --out "$BATCH/$name/layout_best.json"
    "$PY" "$BATCH/check_archives.py" "$BATCH/$name" "$family" "$seed"
elif [[ "$mode" == reval ]]; then
    test -s "$BATCH/$name/archive_verification.json" && test -s "$BATCH/$name/test_metrics.json"
    exec "$PY" -u "$BATCH/coco_reval/reval.py" --repo "$REPO" --run "$BATCH/$name" --device '' --out "$BATCH/coco_reval/$name"
else
    echo "Unknown mode $mode";exit 2
fi
