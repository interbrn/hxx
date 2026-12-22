#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || $1 != GPU-* ]]; then
    echo "Pass one idle physical GPU UUID (GPU-...)." >&2
    exit 2
fi
cd /mnt/data/home_data/huangxinxin/undergraduate-github
export CUDA_VISIBLE_DEVICES="$1"
exec /home/huangxinxin/undergraduate/.venv/bin/python -u train.py --profile server_full --experiment ratio2_p3_half_centered_mul --data /mnt/data/home_data/huangxinxin/undergraduate-github/runs/detect/ratio2_gh_setup_ru68lzef/G_data.yaml --data-root /mnt/data/home_data/huangxinxin/undergraduate/RGBT-3M --coco-weights /mnt/data/home_data/huangxinxin/undergraduate/.protocol_a_launch_RDJNiW/yolov8n.pt --no-test-after-train --name G --project /mnt/data/home_data/huangxinxin/undergraduate-github/runs/detect/ratio2_gh_setup_ru68lzef --epochs 100 --batch 16 --nbs 64 --workers 4 --seed 0 --cls 0.5 --optimizer AdamW --lr0 0.001 --lrf 0.01 --weight-decay 0.0005 --warmup-epochs 3.0 --warmup-momentum 0.8 --warmup-bias-lr 0.0 --imgsz 480 640 --device ''
