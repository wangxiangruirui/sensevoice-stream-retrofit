#!/bin/bash
set -eu
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
IMG=docker.v2.aispeech.com/sjtu/sjtu_yukai-xiangrui.wang-sensevoice:torch2.11.0-cu128
echo "vc submit -p pdgpu-a10 -j sv2-prefix-lm-dev -n 1 -c 32 -m 128G -g 4 --exclude d6-hpc-gpu-038 -i ${IMG} --cmd 'bash ${ROOT}/train/jobs/run_prefix_lm_gate.sh' -pj none"
