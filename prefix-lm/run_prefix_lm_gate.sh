#!/bin/bash
# Run dev prefix-beam and external LM gate in the project torch container.
# This script evaluates the frozen dynamic checkpoint only. It submits no training.
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT"
CK=train/runs/dynamic_selected/best.pt
SHA=9ba6bd0cd7041da909ec16fe7a6f63b9ec29b2c5a2c6f5b3bb43c94aab4a4ac4
LM=lm/libri_train_trigram.min2.json.gz
OUT=delegation/eval_gate
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run_one() {
  local gpu="$1" subset="$2" tier="$3" weight="$4" tag="$5"
  CUDA_VISIBLE_DEVICES="$gpu" python eval/prefix_lm_eval.py \
    --root "$ROOT" --checkpoint "$CK" --checkpoint-sha256 "$SHA" \
    --subset "$subset" --tier-ms "$tier" --lm "$LM" --lm-weight "$weight" \
    --beam-size 10 --token-top-k 40 --max-utts 400 \
    --out "$OUT/${subset}_${tier}_${tag}.json" \
    > "$OUT/${subset}_${tier}_${tag}.log" 2>&1
}
# One LM-free beam and one LM fusion run per dev cell. Four workers per wave.
run_one 0 dev-clean 300 0.0 beam & p1=$!
run_one 1 dev-clean 660 0.0 beam & p2=$!
run_one 2 dev-other 300 0.0 beam & p3=$!
run_one 3 dev-other 660 0.0 beam & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
run_one 0 dev-clean 960 0.0 beam & p1=$!
run_one 1 dev-other 960 0.0 beam & p2=$!
run_one 2 dev-clean 300 0.2 lm02 & p3=$!
run_one 3 dev-clean 660 0.2 lm02 & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
run_one 0 dev-other 300 0.2 lm02 & p1=$!
run_one 1 dev-other 660 0.2 lm02 & p2=$!
run_one 2 dev-clean 960 0.2 lm02 & p3=$!
run_one 3 dev-other 960 0.2 lm02 & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
python - <<'PY'
import json, glob
rows=[]
for p in sorted(glob.glob('delegation/eval_gate/*.json')):
    if '_beam.json' not in p and '_lm02.json' not in p: continue
    x=json.load(open(p)); c=x['counts']; rows.append({'file':p,'subset':x['subset'],'tier_ms':x['tier_ms'],'mode':'lm02' if x['lm_weight'] else 'beam','greedy_wer':x['greedy_wer'],'beam_wer':x['beam_wer'],'lm_wer':x['lm_wer'],'oracle_coverage':x['oracle_coverage'],'device':x['device']})
json.dump(rows,open('delegation/eval_gate/dev_summary.json','w'),indent=2)
print(json.dumps(rows,indent=2))
PY
