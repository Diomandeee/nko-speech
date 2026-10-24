#!/usr/bin/env python3
"""Lexicon-constrained decoding of the toned `nko` head (secondary system, not pre-registered): CTC prefix beam
search over dumped log-probs -> N-best toned strings -> the best one whose words are all in written_lexicon.txt
(189K toned written forms), else the greedy string. Scored like train_tone.eval: aligned-vowel tone accuracy and
round-2 continuity metrics, on the model's lexicon letters.

  python3 rescore_lexicon.py --logits eval/logits_r4.npz --index r4/index.jsonl --lexicon written_lexicon.txt --out eval/lexicon_r4.json [--beam 16] [--margin 6]
"""
import argparse, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tone_tier as T
from train_tone import CLS_OF, tone_score
from train_toned import score, edit

NEG = -1e30


def lse(a, b):
    if a == NEG: return b
    if b == NEG: return a
    m = max(a, b); return m + math.log(math.exp(a - m) + math.exp(b - m))


def prefix_beam(lp, vocab, beam=16, prune=-12.0):
    """CTC prefix beam search. lp: (T, V) log-probs with blank 0. Returns [(string, logprob)] best first."""
    beams = {(): (0.0, NEG)}  # prefix -> (p_blank, p_nonblank)
    for t in range(lp.shape[0]):
        row = lp[t]; keep = [v for v in range(len(row)) if row[v] > row.max() + prune]
        nb = {}
        for pre, (pb, pnb) in beams.items():
            tot = lse(pb, pnb)
            # blank
            b0, n0 = nb.get(pre, (NEG, NEG)); nb[pre] = (lse(b0, tot + row[0]), n0)
            for v in keep:
                if v == 0: continue
                c = v - 1
                if pre and pre[-1] == c:  # repeat: extend only from blank-ended path, else collapse
                    b1, n1 = nb.get(pre, (NEG, NEG)); nb[pre] = (b1, lse(n1, pnb + row[v]))
                    npre = pre + (c,); b2, n2 = nb.get(npre, (NEG, NEG)); nb[npre] = (b2, lse(n2, pb + row[v]))
                else:
                    npre = pre + (c,); b2, n2 = nb.get(npre, (NEG, NEG)); nb[npre] = (b2, lse(n2, tot + row[v]))
        beams = dict(sorted(nb.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    out = [(''.join(vocab[c] for c in pre), lse(pb, pnb)) for pre, (pb, pnb) in beams.items()]
    return sorted(out, key=lambda x: -x[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--logits'); ap.add_argument('--index'); ap.add_argument('--lexicon')
    ap.add_argument('--out'); ap.add_argument('--beam', type=int, default=16); ap.add_argument('--margin', type=float, default=6.0)
    a = ap.parse_args()
    lex = {T.written_norm(l.rstrip('\n')) for l in open(a.lexicon, encoding='utf-8') if l.strip()}
    z = np.load(a.logits, allow_pickle=True); vocab = list(z['vocab'])
    rows = {r['id']: r for r in map(json.loads, open(a.index, encoding='utf-8')) if r['heldout']}
    items_lex, items_greedy, cont_lex, cont_greedy, hyps = [], [], [], [], []
    n_in_lex = 0
    for cid in [k for k in z.files if k != 'vocab']:
        r = rows[cid]; lp = z[cid].astype(np.float32); nbest = prefix_beam(lp, vocab, a.beam)
        greedy = nbest[0][0].strip(); best = greedy; found = False
        for s, p in nbest:
            toks = [T.written_norm(w) for w in s.split()]
            if toks and all(w in lex for w in toks) and p >= nbest[0][1] - a.margin:
                best = ' '.join(toks); found = True; break
        n_in_lex += found
        for sysn, h, its, cont in (('lexicon', best, items_lex, cont_lex), ('beam_greedy', greedy, items_greedy, cont_greedy)):
            w = T.written_norm(h.replace(' ', '')); seg, labs = T.decompose(w)
            its.append((r['seg'], r['cls'], seg, [CLS_OF.get(l, -1) for l in labs], r['marked'])); cont.append((r['nko'], w, r['marked']))
        hyps.append({'id': cid, 'ref': r['ref'] if 'ref' in r else r['nko'], 'greedy': greedy, 'lexicon': best, 'in_lex': found})
    res = {'n': len(hyps), 'share_in_lexicon': n_in_lex / max(1, len(hyps)), 'beam': a.beam, 'margin': a.margin,
           'tone': {'lexicon': tone_score(items_lex), 'beam_greedy': tone_score(items_greedy)},
           'round2_metrics': {'lexicon': score(cont_lex), 'beam_greedy': score(cont_greedy)}}
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)
    with open(a.out.replace('.json', '_hyps.jsonl'), 'w', encoding='utf-8') as f:
        for h in hyps: f.write(json.dumps(h, ensure_ascii=False) + '\n')
    print('LEXICON', json.dumps({k: {'marked_acc': round(v['marked']['acc'], 3), 'all_acc': round(v['all']['acc'], 3)} for k, v in res['tone'].items()}),
          'toned_cer', {k: round(v['all']['toned_cer'], 3) for k, v in res['round2_metrics'].items()}, 'in_lex', round(res['share_in_lexicon'], 3), flush=True)


if __name__ == '__main__':
    main()
