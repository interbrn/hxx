#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || $1 != GPU-* ]]; then
    echo "Pass one idle physical GPU UUID (GPU-...)." >&2
    exit 2
fi
cd /mnt/data/home_data/huangxinxin/undergraduate-github
export CUDA_VISIBLE_DEVICES="$1"
exec /home/huangxinxin/undergraduate/.venv/bin/python -u train.py --profile server_full --experiment ratio2_cross_layer_ir_align --data /mnt/data/home_data/huangxinxin/undergraduate-github/runs/detect/ratio2_gh_setup_ru68lzef/H_data.yaml --data-root /mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M --coco-weights /mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt --no-test-after-train --name H --project /mnt/data/home_data/huangxinxin/undergraduate-github/runs/detect/ratio2_gh_setup_ru68lzef --epochs 100 --batch 16 --nbs 64 --workers 4 --seed 0 --cls 0.5 --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005 --warmup-epochs 3.0 --warmup-momentum 0.8 --warmup-bias-lr 0.0 --imgsz 480 640 --shared-init-weights /mnt/data/home_data/huangxinxin/undergraduate-github/runs/detect/ratio2_gh_setup_ru68lzef/H_initialization.pt --shared-init-sha256 8884179bc258ebc181fa81999dfaa86d7394443c8fb348a31d7bdc1b04d0aa8a --device ''
