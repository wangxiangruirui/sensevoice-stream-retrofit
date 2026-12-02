#!/bin/bash
set -euo pipefail
ROOT=/mnt/cloudstorfs/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT"; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 --master_port=29871 train/train_sv_stream.py \
 --config train/configs/p2_distill_eval.yaml --init-weights train/runs/p2_distill_enhanced/last.pt \
 --run-name p2_distill_eval --out-dir train/evals --epochs 1 --max-steps 1 \
 --limit-train-utts 64 --limit-val-utts 100 --val-tiers 5,11,16 --save-every-steps 0 --log-every-steps 1 \
 2>&1 | tee train/logs/p2_distill_eval_8gpu.log
