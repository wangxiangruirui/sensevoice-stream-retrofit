from __future__ import annotations
import gzip,json,math,re

def words(text): return re.findall(r"[A-Z]+(?:'[A-Z]+)?", (text or '').upper().replace('-',' ').replace('/',' '))

class WordNGramLM:
    def __init__(self,path,alpha=.1,unk='<unk>'):
        with gzip.open(path,'rt',encoding='utf8') as f:self.m=json.load(f)
        self.alpha=float(alpha); self.unk=unk; self.uni=self.m['unigram']; self.bi={tuple(k.split('\t')):v for k,v in self.m['bigram'].items()}; self.tri={tuple(k.split('\t')):v for k,v in self.m['trigram'].items()}; self.total=sum(self.uni.values()); self.vocab=max(1,len(self.uni)); self.bi_tot={}; self.tri_tot={}
        for (a,b),v in self.bi.items(): self.bi_tot[a]=self.bi_tot.get(a,0)+v
        for (a,b,c),v in self.tri.items(): self.tri_tot[(a,b)]=self.tri_tot.get((a,b),0)+v
    def _p(self, hist, tok):
        tok=tok if tok in self.uni else self.unk
        if len(hist)>=2 and (hist[-2],hist[-1],tok) in self.tri:
            c=self.tri[(hist[-2],hist[-1],tok)]; d=self.tri_tot[(hist[-2],hist[-1])]; return (c+self.alpha)/(d+self.alpha*self.vocab)
        if hist and (hist[-1],tok) in self.bi:
            c=self.bi[(hist[-1],tok)]; d=self.bi_tot[hist[-1]]; return (c+self.alpha)/(d+self.alpha*self.vocab)
        c=self.uni.get(tok,0); return (c+self.alpha)/(self.total+self.alpha*self.vocab)
    def score_words(self, seq, add_eos=False):
        toks=['<s>','<s>']+list(seq)+(['</s>'] if add_eos else []); return sum(math.log(self._p(toks[:i],toks[i])) for i in range(2,len(toks)))
    def score_text(self,text,add_eos=False): return self.score_words(words(text),add_eos)
    def score_token_ids(self,ids,tokens,add_eos=False):
        # SentencePiece pieces become words at ▁ boundaries. IDs 0/1/2 are ignored.
        out=[]; cur=''
        for i in ids:
            if i in (0,1,2) or i<0 or i>=len(tokens): continue
            p=tokens[i]
            if p.startswith('▁'):
                if cur: out.append(cur); cur=''
                cur=p[1:]
            else: cur+=p
        if cur: out.append(cur)
        return self.score_words(out,add_eos)
