#!/bin/bash
set -euo pipefail
ROOT=/mnt/cloudstorfs/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT"; mkdir -p train/runs/p2_distill_enhanced train/logs
HOSTN=$(hostname); case "$HOSTN" in *d6-hpc-gpu-038*) echo badhost; exit 9;; esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --master_port=29861 train/train_ctc_distill.py \
 --config train/configs/g3_eval.yaml --init-weights train/runs/g3_fixed_c5/best.pt \
 --out-dir train/runs/p2_distill_enhanced --max-steps 100 --limit-train-utts 4096 --batch-size 4 --student-tier 5 \
 --teacher-temperature-start 3.0 --teacher-temperature-end 2.0 --distill-weight 0.5 --spike-weight 0.1 --lr 1e-5 \
 2>&1 | tee train/logs/p2_distill_enhanced_8gpu.log
