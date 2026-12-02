"""Raw-wave CTC prefix-beam and external word-LM evaluation.

Runs the existing public streaming encoder, keeps prefix state across blocks, and
reports greedy, beam, and shallow-fusion hypotheses. Designed for container use.
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
from typing import Sequence

import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def frame_count(samples, final):
    if final:
        mel=max(0,1+(samples-400)//160)
        return (mel+5)//6
    return max(0,1+(samples-880)//960)

def edit(ref, hyp):
    n,m=len(ref),len(hyp); d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0]=i
    for j in range(m+1): d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j]=min(d[i-1][j-1]+(ref[i-1]!=hyp[j-1]), d[i-1][j]+1, d[i][j-1]+1)
    return d[n][m]

def token_edit(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        cur = [i]
        for j, y in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def piece_words(ids, tokens):
    out = []
    current = ""
    for token_id in ids:
        if token_id in (0, 1, 2) or token_id < 0 or token_id >= len(tokens):
            continue
        piece = tokens[token_id]
        if piece.startswith("▁"):
            if current:
                out.append(current)
            current = piece[1:]
        else:
            current += piece
    if current:
        out.append(current)
    return out

def words(text):
    import re
    return re.findall(r"[A-Z]+(?:'[A-Z]+)?", str(text or '').upper().replace('-',' ').replace('/',' '))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--checkpoint-sha256',required=True)
    ap.add_argument('--manifest',type=Path,default=None)
    ap.add_argument('--subset',choices=['dev-clean','dev-other','test-clean','test-other'],required=True)
    ap.add_argument('--tier-ms',type=int,choices=[300,360,660,960],required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--lm',type=Path,default=None)
    ap.add_argument('--lm-weight',type=float,default=0.0)
    ap.add_argument('--length-bonus',type=float,default=0.0,
                    help='bonus per completed word during final candidate reranking')
    ap.add_argument('--lm-normalize',action='store_true',
                    help='normalize LM score by completed word count')
    ap.add_argument('--beam-size',type=int,default=10)
    ap.add_argument('--token-top-k',type=int,default=40)
    ap.add_argument('--max-utts',type=int,default=0)
    args=ap.parse_args()
    root=args.root.resolve(); original=root.parents[1]
    sys.path[:0]=[str(root), str(root/'model'),str(root/'data'),str(root/'train'),str(original/'eval')]
    import torch, soundfile as sf
    from streaming_sensevoice import load_streaming_sensevoice
    from svstream.features import StreamingFeatureExtractor
    from svstream import manifest
    from sv_stream_lib import SpTokenizer, norm_text, greedy_decode
    from ctc_prefix_beam import CTCBeamSearch
    from lm.word_ngram import WordNGramLM
    ck=args.checkpoint.resolve(); assert digest(ck)==args.checkpoint_sha256
    payload=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    cfg=payload['config']; model_dir=Path(cfg['model_dir'])
    sv=load_streaming_sensevoice(str(model_dir),device='cpu',pos_offset=4,attention_mode='block_bidirectional',history_multiplier=3,verbose=False)
    sv.model.load_state_dict(payload['model'],strict=True); del payload
    device='cuda' if torch.cuda.is_available() else 'cpu'; sv.to(device).eval()
    tok=SpTokenizer(str(model_dir/'chn_jpn_yue_eng_ko_spectok.bpe.model'),str(model_dir/'tokens.json'))
    fe=StreamingFeatureExtractor(cmvn_file=str(model_dir/'am.mvn'),dither=0.0)
    lm=WordNGramLM(str(args.lm)) if args.lm else None
    manifest_path=args.manifest or (root/'data'/'manifest_dev.jsonl' if args.subset.startswith('dev') else root/'data'/'manifest_test.jsonl')
    utts=[u for u in manifest.read_manifest_jsonl(str(manifest_path)) if u.subset==args.subset]
    if args.max_utts: utts=utts[:args.max_utts]
    tier=args.tier_ms//60; packet=args.tier_ms*16
    args.out.parent.mkdir(parents=True,exist_ok=True); pred_path=args.out.with_suffix('.jsonl')
    totals={'ref_words':0,'greedy_errors':0,'beam_errors':0,'lm_errors':0,
            'oracle_hits':0,'oracle_token_errors':0,'utts':0}
    rows=[]; t0=time.perf_counter()
    with torch.inference_mode():
      for ni,utt in enumerate(utts):
        wave,sr=sf.read(utt.audio_path,dtype='float32',always_2d=False)
        assert sr==16000 and wave.ndim==1 and len(wave)==utt.num_samples
        nblocks=math.ceil(len(wave)/packet); fst=fe.new_state()
        state=sv.init_state(1,tier_frames=tier,max_tier_frames=16,device=device,attention_mode='block_bidirectional',history_multiplier=3)
        # Generate acoustic N-best without LM. External LM is applied only at
        # final reranking, so it cannot distort prefix pruning.
        beam=CTCBeamSearch(args.beam_size,args.token_top_k,0,tok.tokens,None,0.0)
        greedy=[]; nframes=0
        for ib in range(nblocks):
            start=ib*packet; end=min(start+packet,len(wave)); final=ib==nblocks-1
            feat,n,fst=fe.push(wave[start:end],final,fst)
            expected=frame_count(end,final)-frame_count(start,False); assert n==expected
            x=torch.from_numpy(feat).to(device).unsqueeze(0)
            out=sv.forward_online(x,state,is_final=final,tier_frames=tier,with_ctc=True)
            lp=torch.log_softmax(out.ctc_logits[0].float(),dim=-1).cpu().tolist()
            beam.consume(lp)
            greedy.extend(out.ctc_logits[0].argmax(-1).cpu().tolist()); nframes+=n
        assert state.finished and nframes==frame_count(len(wave),True)
        nbest=beam.nbest(args.beam_size,finalize=False)
        lm_nbest=[]
        for ids, acoustic, _ in nbest:
            word_count=len(piece_words(ids,tok.tokens))
            lm_score=lm.score_token_ids(ids,tok.tokens,add_eos=True) if lm else 0.0
            lm_value=lm_score / max(1,word_count) if args.lm_normalize else lm_score
            final_score=acoustic + args.lm_weight*lm_value + args.length_bonus*word_count
            lm_nbest.append((ids,acoustic,args.lm_weight*lm_value + args.length_bonus*word_count,final_score,word_count,lm_score))
        lm_nbest.sort(key=lambda x:x[3],reverse=True)
        beam_ids=list(nbest[0][0]) if nbest else []
        lm_ids=list(lm_nbest[0][0]) if lm_nbest else []
        greedy_ids=greedy_decode(greedy)
        ref_ids=tok.encode(norm_text(utt.transcript,lower=True))
        oracle=any(tuple(ref_ids)==tuple(x[0]) for x in nbest)
        oracle_token_error=min(token_edit(ref_ids, list(x[0])) for x in nbest) if nbest else len(ref_ids)
        refw=words(utt.transcript)
        hyps=[tok.decode(greedy_ids),tok.decode(beam_ids),tok.decode(lm_ids)]
        er=[edit(refw,words(x)) for x in hyps]
        totals['ref_words']+=len(refw); totals['greedy_errors']+=er[0]; totals['beam_errors']+=er[1]; totals['lm_errors']+=er[2]; totals['oracle_hits']+=int(oracle); totals['oracle_token_errors']+=oracle_token_error; totals['utts']+=1
        rows.append({'utterance_id':utt.utterance_id,'subset':utt.subset,'reference':utt.transcript,'greedy_hypothesis':hyps[0],'beam_hypothesis':hyps[1],'lm_hypothesis':hyps[2],'greedy_token_ids':greedy_ids,'beam_token_ids':beam_ids,'oracle_hit':oracle,'oracle_token_error':oracle_token_error,'beam_size':args.beam_size,'token_top_k':args.token_top_k,'lm_weight':args.lm_weight,'length_bonus':args.length_bonus,'lm_normalize':args.lm_normalize,'block_frames':tier,'n_frames':nframes})
        if (ni+1)%100==0: print(json.dumps({'event':'progress','done':ni+1,'total':len(utts)}),flush=True)
    pred_path.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows)+'\n',encoding='utf8')
    out={'status':'completed','subset':args.subset,'tier_ms':args.tier_ms,'device':device,'checkpoint_sha256':args.checkpoint_sha256,'manifest_sha256':digest(manifest_path),'lm':str(args.lm) if args.lm else None,'lm_sha256':digest(args.lm) if args.lm else None,'lm_weight':args.lm_weight,'length_bonus':args.length_bonus,'lm_normalize':args.lm_normalize,'beam_size':args.beam_size,'token_top_k':args.token_top_k,'counts':totals,'greedy_wer':100*totals['greedy_errors']/max(1,totals['ref_words']),'beam_wer':100*totals['beam_errors']/max(1,totals['ref_words']),'lm_wer':100*totals['lm_errors']/max(1,totals['ref_words']),'oracle_coverage':totals['oracle_hits']/max(1,totals['utts']),'oracle_token_error_rate':totals['oracle_token_errors']/max(1,totals['utts']),'wall_s':time.perf_counter()-t0,'predictions_sha256':digest(pred_path)}
    args.out.write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))
if __name__=='__main__': main()
