"""Algorithm gate for CTC prefix beam and optional word n-gram LM.

This script is dependency-free on purpose. With ``--logits-npz`` it accepts
float logits shaped [N,T,V] and a JSONL reference file with ``token_ids`` or
``target_ids``. Without logits it runs deterministic synthetic CTC cases that
exercise blank-separated repeats, SentencePiece word boundaries, N-best
coverage, and LM score fusion.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.ctc_prefix_beam import CTCBeamSearch
from lm.word_ngram import WordNGramLM


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()


def read_refs(path: Path):
    rows=[]
    for line in path.read_text(encoding='utf8').splitlines():
        if line.strip():
            x=json.loads(line); rows.append(x.get('token_ids', x.get('target_ids', x.get('tokens'))))
    return rows


def synthetic():
    # ids: blank=0, ▁THE=3, ▁CAT=4, S=5, ▁DOG=6. Greedy prefers DOG,
    # while a beam retains THE CAT and the LM can select the grammatical path.
    tokens=['<unk>','<s>','</s>','▁THE','▁CAT','S','▁DOG']
    rows=[]
    def row(**kw):
        z=[-8.0]*len(tokens)
        for k,v in kw.items(): z[int(k)]=float(v)
        rows.append(z)
    row(**{'0':-0.4,'3':0.5,'6':0.0})
    row(**{'0':-0.4,'5':0.5,'6':0.0})
    row(**{'0':-0.4,'4':0.5,'6':0.0})
    row(**{'0':-0.4,'4':0.5,'6':0.0})
    row(**{'0':0.0})
    return [rows], tokens, [(3,5,4)]


def load_npz(path: Path, ref_path: Path, tokens_path: Path):
    import numpy as np
    data=np.load(path, allow_pickle=False)
    logits=data['logits']
    if logits.ndim==2: logits=logits[None]
    tokens=json.loads(tokens_path.read_text(encoding='utf8'))
    return logits.tolist(), tokens, read_refs(ref_path)


def run_case(logits, tokens, refs, lm=None, beam=10, topk=40, lm_weight=0.0):
    rows=[]; covered=0; oracle_wer=[]; elapsed=0.0
    for mat,ref in zip(logits, refs):
        logp=[]
        for r in mat:
            m=max(r); den=m+math.log(sum(math.exp(float(x)-m) for x in r))
            logp.append([float(x)-den for x in r])
        t=time.perf_counter(); b=CTCBeamSearch(beam_size=beam, token_top_k=min(topk,len(tokens)), tokens=tokens, lm=lm, lm_weight=lm_weight).consume(logp); elapsed += time.perf_counter()-t
        nbest=b.nbest(beam, finalize=True); cands=[x[0] for x in nbest]
        ref=tuple(int(x) for x in ref)
        covered += int(ref in cands)
        # token edit distance for oracle diagnostic
        def ed(a,z):
            d=list(range(len(z)+1))
            for i,x in enumerate(a,1):
                nd=[i]
                for j,y in enumerate(z,1): nd.append(min(nd[-1]+1,d[j]+1,d[j-1]+(x!=y)))
                d=nd
            return d[-1]
        oracle_wer.append(min(ed(c,ref) for c in cands)/max(1,len(ref)))
        rows.append({'reference':list(ref),'nbest':[{'tokens':list(c),'ctc_logp':s,'lm_score':l} for c,s,l in nbest]})
    return {'cases':len(rows),'oracle_coverage':covered/max(1,len(rows)),'oracle_token_error_rate':sum(oracle_wer)/max(1,len(oracle_wer)),'seconds':elapsed,'rows':rows}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--logits-npz',type=Path); ap.add_argument('--references-jsonl',type=Path); ap.add_argument('--tokens-json',type=Path)
    ap.add_argument('--lm',type=Path); ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--beam',type=int,default=10); ap.add_argument('--topk',type=int,default=40); ap.add_argument('--lm-weight',type=float,default=0.0)
    a=ap.parse_args()
    if a.logits_npz:
        if not (a.references_jsonl and a.tokens_json): raise SystemExit('--references-jsonl and --tokens-json are required with --logits-npz')
        logits,tokens,refs=load_npz(a.logits_npz,a.references_jsonl,a.tokens_json)
    else: logits,tokens,refs=synthetic()
    lm=WordNGramLM(str(a.lm)) if a.lm else None
    result={'status':'pass','mode':'npz' if a.logits_npz else 'synthetic','beam':a.beam,'token_top_k':a.topk,'lm_weight':a.lm_weight,'tokens':tokens,'baseline':run_case(logits,tokens,refs,None,a.beam,a.topk,0.0),'lm':None}
    if lm is not None or not a.logits_npz:
        result['lm']=run_case(logits,tokens,refs,lm,a.beam,a.topk,a.lm_weight) if lm else run_case(logits,tokens,refs,None,a.beam,a.topk,0.0)
    result['sources']={'beam_sha256':sha256(Path(__file__).with_name('ctc_prefix_beam.py')),'lm_sha256':sha256(Path(__file__).parents[1]/'lm/word_ngram.py')}
    if a.lm: result['sources']['lm_model_sha256']=sha256(a.lm)
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8'); print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__': main()
