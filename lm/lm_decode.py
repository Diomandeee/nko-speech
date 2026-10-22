#!/usr/bin/env python3
"""Program v2 task 4: language plane v0 for the Latin head.

Word-level interpolated Kneser-Ney trigram over normalized training transcripts, fused into a CTC prefix beam search
at word boundaries (shallow fusion), plus a word insertion bonus and an out-of-vocabulary prefix penalty.

Normalization (identical to the MALIBA-AI leaderboard's): bracket tags dropped, lowercase, every non-word,
non-space character removed, whitespace collapsed. The LM never sees validation or benchmark text: it is built
from corrected_pairs_290k.jsonl minus every id in the validation refs.

  build   --pairs corrected_pairs_290k.jsonl --exclude refs.jsonl --out lm.pkl
  logits  --ckpt D.pt --feat-dir valfeat --ids ids.txt --out val_logits.npz      (validation features)
  logits  --ckpt D.pt --bench-feats bench_feats_fp16.npz --out bench_logits.npz   (benchmark, pieces joined)
  tune    --lm lm.pkl --logits val_logits.npz --refs refs.jsonl --grid "alpha=0.3,0.5,0.8 beta=0,1,2"
  bench   --lm lm.pkl --logits bench_logits.npz --alpha A --beta B --out bench_lm.csv
"""
import argparse, collections, json, math, pickle, re, sys, time
import numpy as np

TAG = re.compile(r'\[[^\]]*\]')


def norm_text(s):
    s = TAG.sub(' ', s).lower()
    s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def norm_word(w):
    if w.startswith('[') and w.endswith(']'):
        return ''
    return re.sub(r'[^\w]', '', w.lower())


class KN3:
    """Interpolated Kneser-Ney trigram (fixed discount), natural-log probabilities, <s> </s> <unk>."""

    def __init__(self, sentences, d=0.75, min_count=1):
        uni = collections.Counter(w for s in sentences for w in s)
        self.vocab = {w for w, c in uni.items() if c >= min_count}
        tri, bi = collections.Counter(), collections.Counter()
        for s in sentences:
            t = ['<s>', '<s>'] + [w if w in self.vocab else '<unk>' for w in s] + ['</s>']
            for i in range(2, len(t)):
                tri[(t[i - 2], t[i - 1], t[i])] += 1
                bi[(t[i - 1], t[i])] += 1
        self.d = d
        # continuation counts
        cont_uni = collections.Counter(w for (_, w) in bi)          # N1+(. w)
        cont_bi = collections.Counter((a, b) for (_, a, b) in tri)   # N1+(. a b)
        self.n_bigram_types = len(bi)
        self.p_uni = {w: c / self.n_bigram_types for w, c in cont_uni.items()}
        self.p_unk_floor = 1.0 / (self.n_bigram_types * 10)
        # bigram level uses continuation counts
        self.bi_ctx = collections.Counter(); self.bi_follow = collections.Counter()
        for (a, b), c in cont_bi.items():
            self.bi_ctx[a] += c; self.bi_follow[a] += 1
        self.cont_bi = cont_bi
        # trigram level uses raw counts
        self.tri = tri; self.tri_ctx = collections.Counter(); self.tri_follow = collections.Counter()
        for (a, b, c), n in tri.items():
            self.tri_ctx[(a, b)] += n; self.tri_follow[(a, b)] += 1
        self.prefixes = set()
        for w in self.vocab:
            for i in range(1, len(w) + 1): self.prefixes.add(w[:i])
        self.cache = {}

    def _pu(self, w):
        return self.p_uni.get(w, self.p_unk_floor)

    def _pb(self, a, w):
        n = self.bi_ctx.get(a, 0)
        if n == 0: return self._pu(w)
        c = self.cont_bi.get((a, w), 0)
        return max(c - self.d, 0) / n + self.d * self.bi_follow[a] / n * self._pu(w)

    def logp(self, a, b, w):
        k = (a, b, w)
        if k in self.cache: return self.cache[k]
        w2 = w if w in self.vocab or w == '</s>' else '<unk>'
        n = self.tri_ctx.get((a, b), 0)
        if n == 0: p = self._pb(b, w2)
        else:
            c = self.tri.get((a, b, w2), 0)
            p = max(c - self.d, 0) / n + self.d * self.tri_follow[(a, b)] / n * self._pb(b, w2)
        v = math.log(max(p, 1e-12)); self.cache[k] = v
        return v


def cmd_build(a):
    excl = {json.loads(l)['id'] for l in open(a.exclude, encoding='utf-8')}
    sents, n_ex = [], 0
    for l in open(a.pairs, encoding='utf-8'):
        r = json.loads(l)
        if r['feat_id'] in excl: n_ex += 1; continue
        s = norm_text(r['latin']).split()
        if s: sents.append(s)
    import lm_decode  # pickle the class under its module name, not __main__
    t0 = time.time(); lm = lm_decode.KN3(sents)
    print(f'LM: {len(sents)} sentences ({n_ex} validation rows excluded), {sum(map(len, sents))} tokens, '
          f'{len(lm.vocab)} word types, {len(lm.tri)} trigrams, {len(lm.prefixes)} prefixes, {time.time()-t0:.0f}s')
    lm.cache = {}
    pickle.dump(lm, open(a.out, 'wb'), protocol=5)


def load_model(ckpt):
    import torch, tempfile, pathlib
    st = torch.load(ckpt, map_location='cpu', weights_only=True)
    w = pathlib.Path(tempfile.mkdtemp(prefix='lmd_'))
    for n, t in st['runtime_sources'].items(): (w / n).write_text(t)
    sys.path.insert(0, str(w)); import v8_model
    m = v8_model.V8(**st['model_configuration']); m.load_state_dict(st['model'], strict=True); m.eval()
    return m, st['vocabulary']['latin'], v8_model


def cmd_logits(a):
    import torch, os
    m, vocab, v8 = load_model(a.ckpt); out = {}
    with torch.no_grad():
        if a.bench_feats:
            z = np.load(a.bench_feats); keys = sorted(str(k) for k in z['keys'])
            for k in keys:
                x = torch.from_numpy(z[f'f_{k}']).float()[None]; o = m(x, torch.tensor([x.shape[1]]))
                out[k] = o['latin'][0, :o['lengths'][0]].log_softmax(-1).numpy().astype(np.float16)
        else:
            ids = [l.strip() for l in open(a.ids) if l.strip()]
            for i in ids:
                x = torch.load(os.path.join(a.feat_dir, 'features', f'{i}.pt'), map_location='cpu', weights_only=True).float()[None]
                o = m(x, torch.tensor([x.shape[1]]))
                out[i] = o['latin'][0, :o['lengths'][0]].log_softmax(-1).numpy().astype(np.float16)
    np.savez(a.out, **{f'l_{k}': v for k, v in out.items()}, keys=np.array(list(out)), vocab=np.array(vocab))
    print('saved', len(out), 'logit matrices ->', a.out)


def lse(x, y):
    if x == -np.inf: return y
    if y == -np.inf: return x
    m = x if x > y else y
    return m + math.log1p(math.exp(-abs(x - y)))


def greedy(lp, vocab):
    path, prev = [], None
    for t in lp.argmax(-1):
        if t != 0 and t != prev: path.append(vocab[t - 1])
        prev = t
    return ''.join(path)


def beam(lp, vocab, lm, alpha, beta, gamma=-4.0, width=24, topk=8, prune=-9.0, oov=-10.0):
    """CTC prefix beam search; LM applied when a word closes (space) and at the end.
    State per prefix: (pb, pnb). LM cache per prefix: (ctx1, ctx2, lm_total, nwords, partial)."""
    sp = vocab.index(' ') + 1 if ' ' in vocab else None
    info = {'': ('<s>', '<s>', 0.0, 0, '')}
    beams = {'': (0.0, -np.inf)}

    def ext_info(prefix, ch):
        a1, a2, tot, nw, part = info[prefix]
        if ch == ' ':
            w = norm_word(part)
            if w:
                tot += lm.logp(a1, a2, w) + (0.0 if w in lm.vocab else oov); a1, a2, nw = a2, w, nw + 1
            return (a1, a2, tot, nw, '')
        return (a1, a2, tot, nw, part + ch)

    def score(prefix, pb, pnb):
        a1, a2, tot, nw, part = info[prefix]
        pen = 0.0
        w = norm_word(part)
        if w and w not in lm.prefixes: pen = gamma
        return lse(pb, pnb) + alpha * tot + beta * nw + pen

    for t in range(lp.shape[0]):
        row = lp[t].astype(np.float64)
        cand = [int(c) for c in np.argsort(row)[::-1][:topk] if row[c] > prune and c != 0]
        p_blank = row[0]; nb = collections.defaultdict(lambda: [-np.inf, -np.inf])
        for prefix, (pb, pnb) in beams.items():
            ptot = lse(pb, pnb)
            e = nb[prefix]; e[0] = lse(e[0], ptot + p_blank)
            last = prefix[-1] if prefix else None
            for c in cand:
                ch = vocab[c - 1]; pc = row[c]
                if ch == last:
                    e[1] = lse(e[1], pnb + pc)            # collapse repeat
                    new = prefix + ch; src = pb + pc      # repeat after blank = new char
                else:
                    new = prefix + ch; src = ptot + pc
                if ch == ' ' and (not prefix or last == ' '):
                    continue                              # no leading or double spaces
                if new not in info: info[new] = ext_info(prefix, ch)
                f = nb[new]; f[1] = lse(f[1], src)
        ranked = sorted(nb.items(), key=lambda kv: score(kv[0], *kv[1]), reverse=True)[:width]
        beams = {k: tuple(v) for k, v in ranked}

    def final(prefix, pb, pnb):
        a1, a2, tot, nw, part = info[prefix]
        w = norm_word(part)
        if w: tot += lm.logp(a1, a2, w) + (0.0 if w in lm.vocab else oov); nw += 1; a1, a2 = a2, w
        tot += lm.logp(a1, a2, '</s>')
        return lse(pb, pnb) + alpha * tot + beta * nw
    best = max(beams.items(), key=lambda kv: final(kv[0], *kv[1]))[0]
    return best


def edit(a, b):
    if a == b: return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1): nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def score_set(hyps, refs):
    ce = cn = we = wn = 0
    for i, h in hyps.items():
        r = norm_text(refs[i]); h = norm_text(h)
        ce += edit(r, h); cn += len(r); we += edit(r.split(), h.split()); wn += len(r.split())
    return 100 * ce / cn, 100 * we / wn


def cmd_tune(a):
    import lm_decode  # noqa: F401
    lm = pickle.load(open(a.lm, 'rb')); z = np.load(a.logits); vocab = [str(v) for v in z['vocab']]
    refs = {json.loads(l)['id']: json.loads(l)['latin'] for l in open(a.refs, encoding='utf-8')}
    keys = [str(k) for k in z['keys']]
    g = {kv.split('=')[0]: [float(x) for x in kv.split('=')[1].split(',')] for kv in a.grid.split()}
    gre = {k: greedy(z[f'l_{k}'].astype(np.float32), vocab) for k in keys}
    c0, w0 = score_set(gre, refs); print(f'greedy: CER {c0:.2f}  WER {w0:.2f}  ({len(keys)} utts, tags stripped, leaderboard normalization)', flush=True)
    res = []
    for al in g['alpha']:
        for be in g['beta']:
            for oo in g.get('oov', [-10.0]):
                t0 = time.time(); hy = {k: beam(z[f'l_{k}'].astype(np.float32), vocab, lm, al, be, oov=oo) for k in keys}
                c, w = score_set(hy, refs); res.append((al, be, oo, c, w))
                print(f'alpha {al} beta {be} oov {oo}: CER {c:.2f}  WER {w:.2f}  ({time.time()-t0:.0f}s)', flush=True)
    best = min(res, key=lambda r: r[3] + r[4]); print('BEST (min CER+WER):', best)
    json.dump({'greedy': [c0, w0], 'grid': res, 'best': best}, open(a.out or 'tune.json', 'w'), indent=1)


def cmd_bench(a):
    import csv
    import lm_decode  # noqa: F401
    lm = pickle.load(open(a.lm, 'rb')); z = np.load(a.logits); vocab = [str(v) for v in z['vocab']]
    keys = sorted((str(k) for k in z['keys']), key=lambda k: (int(k.split('_')[0]), int(k.split('_')[1])))
    by = collections.defaultdict(list)
    for k in keys: by[int(k.split('_')[0])].append(beam(z[f'l_{k}'].astype(np.float32), vocab, lm, a.alpha, a.beta, oov=a.oov))
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['id', 'text'])
        for i in sorted(by): w.writerow([i, norm_text(' '.join(by[i]))])
    print('wrote', a.out, len(by), 'rows')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    b = s.add_parser('build'); b.add_argument('--pairs'); b.add_argument('--exclude'); b.add_argument('--out')
    lg = s.add_parser('logits'); lg.add_argument('--ckpt'); lg.add_argument('--feat-dir'); lg.add_argument('--ids'); lg.add_argument('--bench-feats'); lg.add_argument('--out')
    t = s.add_parser('tune'); t.add_argument('--lm'); t.add_argument('--logits'); t.add_argument('--refs'); t.add_argument('--grid'); t.add_argument('--out')
    bn = s.add_parser('bench'); bn.add_argument('--lm'); bn.add_argument('--logits'); bn.add_argument('--alpha', type=float); bn.add_argument('--beta', type=float); bn.add_argument('--oov', type=float, default=-10.0); bn.add_argument('--out')
    a = p.parse_args(); {'build': cmd_build, 'logits': cmd_logits, 'tune': cmd_tune, 'bench': cmd_bench}[a.cmd](a)
