"""Dependency-free CTC prefix beam search with optional word LM.

The scorer keeps blank and non-blank probabilities per token prefix. LM scores
are applied when a SentencePiece prefix completes a word and once at finalization.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

NEG_INF = -float("inf")

def logaddexp(a: float, b: float) -> float:
    if a == NEG_INF: return b
    if b == NEG_INF: return a
    if a < b: a, b = b, a
    return a + math.log1p(math.exp(b - a))

@dataclass
class PrefixHyp:
    tokens: Tuple[int, ...]
    p_blank: float
    p_nonblank: float
    score: float
    lm_score: float = 0.0

    @property
    def total(self):
        return logaddexp(self.p_blank, self.p_nonblank)

class CTCBeamSearch:
    def __init__(self, beam_size=10, token_top_k=40, blank_id=0, tokens=None, lm=None, lm_weight=0.0):
        self.beam_size=int(beam_size); self.token_top_k=int(token_top_k); self.blank_id=int(blank_id)
        self.tokens=tokens; self.lm=lm; self.lm_weight=float(lm_weight)
        self.hyps={(): PrefixHyp((), 0.0, NEG_INF, 0.0, 0.0)}
        self.frames=0

    def _word_list(self, ids: Tuple[int, ...], completed_only: bool = False):
        if self.tokens is None:
            return []
        words = []
        current = ""
        for token_id in ids:
            if token_id in (0, 1, 2) or token_id < 0 or token_id >= len(self.tokens):
                continue
            piece = self.tokens[token_id]
            if piece.startswith("▁"):
                if current:
                    words.append(current)
                current = piece[1:]
            else:
                current += piece
        if current and not completed_only:
            words.append(current)
        return words

    def _lm_total(self, ids: Tuple[int, ...], final: bool = False) -> float:
        if self.lm is None or self.tokens is None:
            return 0.0
        return float(self.lm.score_words(
            self._word_list(ids, completed_only=not final), add_eos=final))

    def _word_boundary_delta(self, old: Tuple[int,...], new: Tuple[int,...]) -> float:
        if self.lm is None or self.tokens is None or len(new) <= len(old):
            return 0.0
        last = self.tokens[new[-1]] if 0 <= new[-1] < len(self.tokens) else ""
        if not last.startswith("▁"):
            return 0.0
        # Charge the word that just became complete. Partial SentencePiece
        # words are excluded from both sides of this difference.
        return self._lm_total(new, final=False) - self._lm_total(old, final=False)

    def consume(self, log_probs):
        for row in log_probs:
            vals=sorted(enumerate(row), key=lambda x:x[1], reverse=True)[:self.token_top_k]
            nxt={}
            for prefix,h in self.hyps.items():
                for tok,lp in vals:
                    tok=int(tok); lp=float(lp); base=h.total
                    if tok==self.blank_id:
                        q=nxt.get(prefix)
                        pb=logaddexp(q.p_blank if q else NEG_INF, base+lp)
                        if q is None: nxt[prefix]=PrefixHyp(prefix,pb,NEG_INF,0.0,h.lm_score)
                        else: q.p_blank=pb
                        continue
                    if prefix and tok==prefix[-1]:
                        # Repeating a token without an intervening blank stays
                        # in the same prefix. A blank-separated repeat extends it.
                        q=nxt.get(prefix)
                        if q is None: nxt[prefix]=PrefixHyp(prefix,NEG_INF,h.p_nonblank+lp,h.lm_score)
                        else: q.p_nonblank=logaddexp(q.p_nonblank,h.p_nonblank+lp)
                        newp=prefix+(tok,)
                        self._merge(nxt,newp,h.p_blank+lp,h.lm_score)
                    else:
                        newp=prefix+(tok,)
                        self._merge(nxt,newp,base+lp,h.lm_score)
            ranked=sorted(nxt.values(), key=lambda x:x.total+self.lm_weight*x.lm_score, reverse=True)[:self.beam_size]
            self.hyps={h.tokens:h for h in ranked}; self.frames+=1
        return self

    def _merge(self,nxt,prefix,p_nonblank,lm_score):
        delta=self._word_boundary_delta(prefix[:-1],prefix)
        q=nxt.get(prefix)
        if q is None: nxt[prefix]=PrefixHyp(prefix,NEG_INF,p_nonblank,lm_score+delta)
        else:
            q.p_nonblank=logaddexp(q.p_nonblank,p_nonblank); q.lm_score=max(q.lm_score,lm_score+delta)

    def nbest(self, n=None, finalize=True):
        n=self.beam_size if n is None else int(n)
        out=[]
        for h in self.hyps.values():
            final_lm = self._lm_total(h.tokens, final=True) - h.lm_score if (
                finalize and self.lm is not None and self.tokens is not None
            ) else 0.0
            out.append((h.tokens,h.total,self.lm_weight*(h.lm_score+final_lm)))
        return sorted(out,key=lambda x:x[1]+x[2],reverse=True)[:n]
