#!/usr/bin/env python3
"""Train a compact interpolated word n-gram LM from LibriSpeech manifests.

The model is intentionally dependency-free so it can run on login nodes. It
stores unigram, bigram and trigram counts with pruning and supports scoring
candidate text from a CTC prefix beam.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, json, math, pathlib, re


def words(text):
    text = (text or '').upper().replace('-', ' ').replace('/', ' ')
    return re.findall(r"[A-Z]+(?:'[A-Z]+)?", text)


def train(paths, min_count=2, limit=0):
    uni = collections.Counter(); bi = collections.Counter(); tri = collections.Counter(); n_sent = 0
    for path in paths:
        with open(path, encoding='utf8') as f:
            for line in f:
                if limit and n_sent >= limit: break
                row=json.loads(line); ws=words(row.get('transcript',''))
                if not ws: continue
                n_sent += 1
                seq=['<s>','<s>']+ws+['</s>']
                uni.update(seq)
                bi.update(zip(seq,seq[1:]))
                tri.update(zip(seq,seq[1:],seq[2:]))
        if limit and n_sent >= limit: break
    tri={k:v for k,v in tri.items() if v>=min_count}
    bi={k:v for k,v in bi.items() if v>=min_count}
    # retain unigrams for all words, including singleton words
    return {'version':1,'order':3,'min_count':min_count,'sentences':n_sent,
            'unigram':dict(uni),'bigram':{'\t'.join(k):v for k,v in bi.items()},
            'trigram':{'\t'.join(k):v for k,v in tri.items()}}


def save(model,path):
    raw=json.dumps(model,ensure_ascii=False,separators=(',',':')).encode()
    with gzip.open(path,'wb',compresslevel=6) as f:f.write(raw)
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(),len(raw)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',action='append',required=True); ap.add_argument('--out',required=True); ap.add_argument('--min-count',type=int,default=2); ap.add_argument('--limit',type=int,default=0)
    a=ap.parse_args(); m=train(a.manifest,a.min_count,a.limit); h,n=save(m,a.out); print(json.dumps({'status':'ok','sentences':m['sentences'],'unigrams':len(m['unigram']),'bigrams':len(m['bigram']),'trigrams':len(m['trigram']),'raw_bytes':n,'sha256':h},indent=2))
