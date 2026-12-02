#!/bin/bash
set -euo pipefail
ROOT=/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v2
cd "$ROOT"
CK=train/runs/dynamic_selected/best.pt
SHA=9ba6bd0cd7041da909ec16fe7a6f63b9ec29b2c5a2c6f5b3bb43c94aab4a4ac4
LM=lm/libri_train_trigram.min2.json.gz
OUT=delegation/eval_gate/diag
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run_one() {
  local gpu="$1" subset="$2" tier="$3" tag="$4" extra="$5"
  CUDA_VISIBLE_DEVICES="$gpu" python eval/prefix_lm_eval.py \
    --root "$ROOT" --checkpoint "$CK" --checkpoint-sha256 "$SHA" \
    --subset "$subset" --tier-ms "$tier" --lm "$LM" --beam-size 20 --token-top-k 80 \
    --max-utts 100 --out "$OUT/${subset}_${tier}_${tag}.json" $extra \
    > "$OUT/${subset}_${tier}_${tag}.log" 2>&1
}
run_one 0 dev-clean 300 beam20 '--lm-weight 0.0' & p1=$!
run_one 1 dev-clean 660 beam20 '--lm-weight 0.0' & p2=$!
run_one 2 dev-other 300 beam20 '--lm-weight 0.0' & p3=$!
run_one 3 dev-other 660 beam20 '--lm-weight 0.0' & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
run_one 0 dev-clean 300 lm_norm '--lm-weight 0.2 --lm-normalize' & p1=$!
run_one 1 dev-clean 660 lm_norm '--lm-weight 0.2 --lm-normalize' & p2=$!
run_one 2 dev-other 300 lm_norm '--lm-weight 0.2 --lm-normalize' & p3=$!
run_one 3 dev-other 660 lm_norm '--lm-weight 0.2 --lm-normalize' & p4=$!
wait "$p1" "$p2" "$p3" "$p4"
python3.11 - <<'PY'
import glob,json,os
rows=[]
for p in sorted(glob.glob('delegation/eval_gate/diag/*.json')):
 x=json.load(open(p)); rows.append({'file':p,'subset':x['subset'],'tier_ms':x['tier_ms'],'tag':os.path.basename(p).split('_')[-1].replace('.json',''),'beam_size':x['beam_size'],'greedy_wer':x['greedy_wer'],'beam_wer':x['beam_wer'],'lm_wer':x['lm_wer'],'oracle_coverage':x['oracle_coverage'],'oracle_token_error_rate':x['oracle_token_error_rate'],'counts':x['counts']})
json.dump(rows,open('delegation/eval_gate/diag_summary.json','w'),indent=2); print(json.dumps(rows,indent=2))
PY
