#!/usr/bin/env python3
"""CTC prefix beam search over the toned `nko` head with shallow fusion of a character n-gram LM (train-toned/build_lm.py),
for phase 6a (PREREG-r6a.md). score = log P_ctc + alpha * log P_lm + beta * len. Returns the N-best strings; the caller
force-aligns the chosen one to get frames for the tone classifier.
"""
import math, pickle
import numpy as np

NEG = -1e30; BOS = '\x02'; MARKS = set('߫߬߭߮߯߰߱߳')


class CharLM:
    """Absolute-discount interpolated backoff over the pickled counts; logprob(context string, next char)."""
    def __init__(self, path):
        d = pickle.load(open(path, 'rb')); self.order, self.d, self.counts, self.vocab = d['order'], d['discount'], d['counts'], d['vocab']
        self.V = len(self.vocab); self.cache = {}

    def prob(self, ctx, ch):
        key = (ctx, ch)
        if key in self.cache: return self.cache[key]
        p = 1.0 / (self.V + 1)  # uniform floor (unknown chars included)
        for n in range(0, self.order):
            c = ctx[len(ctx) - n:] if n else ''
            if n > len(ctx): break
            tab = self.counts[n].get(c)
            if not tab: continue
            tot = sum(tab.values()); k = len(tab)
            p = max(tab.get(ch, 0) - self.d, 0) / tot + (self.d * k / tot) * p
        self.cache[key] = p; return p

    def logprob(self, ctx, ch): return math.log(self.prob(ctx[-(self.order - 1):] if self.order > 1 else '', ch))


def lse(a, b):
    if a == NEG: return b
    if b == NEG: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))


def prefix_beam_lm(lp, vocab, lm=None, alpha=0.5, beta=0.5, beam=16, prune=-12.0):
    """lp: (T, V+1) log-probs, blank 0; vocab[c] for id c+1. -> [(string, fused score, ctc logprob)] best first.
    The LM scores every emitted character (including spaces); the first character follows the BOS context."""
    beams = {(): (0.0, NEG, 0.0)}  # prefix -> (p_blank, p_nonblank, lm_logprob of the prefix)
    for t in range(lp.shape[0]):
        row = lp[t]; keep = np.where(row > row.max() + prune)[0]
        nb = {}
        def acc(pre, pb, pnb, lmv):
            b0, n0, _ = nb.get(pre, (NEG, NEG, lmv)); nb[pre] = (lse(b0, pb), lse(n0, pnb), lmv)
        for pre, (pb, pnb, lmv) in beams.items():
            tot = lse(pb, pnb); acc(pre, tot + row[0], NEG, lmv)
            ctx = BOS * (lm.order - 1) + ''.join(vocab[c] for c in pre if vocab[c] not in MARKS) if lm else ''  # letters only
            for v in keep:
                if v == 0: continue
                c = int(v) - 1; ch = vocab[c]; add = alpha * lm.logprob(ctx, ch) if (lm and ch not in MARKS) else 0.0
                if pre and pre[-1] == c:
                    acc(pre, NEG, pnb + row[v], lmv)                    # repeat collapses
                    acc(pre + (c,), NEG, pb + row[v], lmv + add)        # new char after a blank
                else:
                    acc(pre + (c,), NEG, tot + row[v], lmv + add)
        def fused(item):
            pre, (pb, pnb, lmv) = item; return lse(pb, pnb) + lmv + beta * len(pre)
        beams = dict(sorted(nb.items(), key=lambda kv: -fused(kv))[:beam])
    out = []
    for pre, (pb, pnb, lmv) in beams.items():
        s = ''.join(vocab[c] for c in pre); ctc = lse(pb, pnb)
        end = alpha * lm.logprob(BOS * (lm.order - 1) + ''.join(ch for ch in s if ch not in MARKS), '\n') if lm else 0.0  # sentence end
        out.append((s, ctc + lmv + end + beta * len(pre), ctc))
    return sorted(out, key=lambda x: -x[1])
