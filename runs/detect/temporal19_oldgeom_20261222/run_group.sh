#!/usr/bin/env bash
set -euo pipefail
BATCH=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=/home/huangxinxin/undergraduate-github
PY=/mnt/data/home_data/huangxinxin/undergraduate/.venv/bin/python
DATA=/mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M
COCO=/mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt
group=${1:?group required}
mode=${2:-train}
case "$group" in
    C_oldgeom) experiment=temporal_feature_up;;
    P2_oldgeom) experiment=temporal_cross_all;;
    *) echo "Unknown group $group";exit 2;;
esac
cd "$REPO"
args=(--profile server_full --experiment "$experiment" --data "$BATCH/inputs/$group.yaml"
      --model "$BATCH/inputs/yolov8n_dual_${group}_ratio2.yaml" --data-root "$DATA" --imgsz 480 640
      --name "$group" --project "$BATCH" --device '' --epochs 100 --batch 16 --nbs 64 --workers 4 --seed 0
      --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005 --warmup-epochs 3
      --warmup-momentum 0.8 --warmup-bias-lr 0 --cos-lr --cls 0.5 --no-aux --save-period 1
      --test-after-train --coco-weights "$COCO")
if [[ "$mode" == check ]]; then
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/train_oldgeom.py" "${args[@]}" --dry-run
    exit
fi
uuid=$(awk -F '\t' -v n="$group" '$1==n {print $3}' "$BATCH/gpu_map.tsv")
test -n "$uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ "$mode" == train ]]; then
    test ! -e "$BATCH/$group" || { echo "Existing run $group";exit 2; }
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/inputs/yolov8n_dual_${group}_ratio2.yaml" --family "$group" --out "$BATCH/inputs/$group.layout.json"
    export EXPECTED_GROUP="$group"
    "$PY" -u "$BATCH/train_checked.py" "${args[@]}"
    CUDA_VISIBLE_DEVICES='' "$PY" "$BATCH/verify_layout.py" --model "$BATCH/$group/weights/best.pt" --family "$group" --out "$BATCH/$group/layout_best.json"
    "$PY" "$BATCH/check_archives.py" "$group"
elif [[ "$mode" == reval ]]; then
    test -s "$BATCH/$group/archive_verification.json" && test -s "$BATCH/$group/test_metrics.json"
    exec "$PY" -u "$BATCH/coco_reval/reval.py" --repo "$REPO" --run "$BATCH/$group" --device '' --out "$BATCH/coco_reval/$group"
else
    echo "Unknown mode $mode";exit 2
fi
