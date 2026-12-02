#!/bin/bash
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT"; mkdir -p train/runs/p2_distill_enhanced
python train/train_ctc_distill.py --config train/configs/g3_eval.yaml --init-weights train/runs/g3_fixed_c5/best.pt --out-dir train/runs/p2_distill_enhanced --max-steps 100 --limit-train-utts 512 --batch-size 4 --student-tier 5 --teacher-temperature-start 3.0 --teacher-temperature-end 2.0 --distill-weight 0.5 --spike-weight 0.1 --lr 1e-5 2>&1 | tee train/logs/p2_distill_enhanced.log
