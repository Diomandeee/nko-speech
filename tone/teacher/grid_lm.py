#!/usr/bin/env python3
"""Phase 6a, dev-split grid over (alpha, beta) for LM-fused letters, on CPU from dumped nko log-probs (PREREG-r6a.md).
Dev = the first 40% of each set's held-out lessons by sorted sha256 hex (PREREG-r6a amendment 18:40Z). Criterion: mean untoned CER (spaces removed) over dev words and dev phrases.

  python3 grid_lm.py --logits eval-r5/logits_E.npz --index r4/index.jsonl r5/phrases/index.jsonl --lm lm/nko_letters6.pkl --out eval-r6a/grid_dev.json
"""
import argparse, hashlib, itertools, json, os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import tone_tier as T
from train_toned import edit
import lm_beam as B

MARKS = set('߫߬߭߮߯߰߱߳')


def dev_lessons(lessons, share=0.4):
    """The first 40% of a set's held-out lessons by sorted sha256 hex (PREREG-r6a amendment)."""
    ls = sorted(set(lessons), key=lambda x: hashlib.sha256(x.encode()).hexdigest()); return set(ls[:int(np.ceil(share * len(ls)))])


def letters(s): return ''.join(T.decompose(w)[0] for w in s.split())


_Z = _LM = _VOC = None


def run(args):
    alpha, beta, ids, refs, sets = args
    global _Z, _LM, _VOC
    err = {'words': [0, 0], 'phrases': [0, 0]}
    for cid in ids:
        lp = _Z[cid].astype(np.float32); nb = B.prefix_beam_lm(lp, _VOC, _LM if alpha > 0 else None, alpha, beta, beam=16)
        hyp = letters(T.written_norm(nb[0][0]) if ' ' not in nb[0][0] else ' '.join(T.written_norm(w) for w in nb[0][0].split()))
        e = err[sets[cid]]; e[0] += edit(refs[cid], hyp); e[1] += len(refs[cid])
    return alpha, beta, {k: v[0] / max(1, v[1]) for k, v in err.items()}


def init(logits, lm):
    global _Z, _LM, _VOC
    _Z = np.load(logits, allow_pickle=True); _VOC = list(_Z['vocab']); _LM = B.CharLM(lm)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--logits'); ap.add_argument('--index', nargs='+'); ap.add_argument('--lm'); ap.add_argument('--out')
    ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    rows = {}
    for p in a.index:
        for l in open(p, encoding='utf-8'):
            r = json.loads(l)
            if r['heldout']: rows[r['id']] = r
    z = np.load(a.logits, allow_pickle=True); held = [k for k in z.files if k != 'vocab' and k in rows]
    dev = {s: dev_lessons([rows[k]['lesson'] for k in held if ('phrases' if rows[k].get('round') == 'p5' else 'words') == s]) for s in ('words', 'phrases')}
    ids = [k for k in held if rows[k]['lesson'] in dev['phrases' if rows[k].get('round') == 'p5' else 'words']]
    json.dump({s: sorted(v) for s, v in dev.items()}, open(os.path.join(os.path.dirname(a.out) or '.', 'dev_lessons.json'), 'w'), indent=1)
    refs = {k: letters(rows[k]['nko']) for k in ids}; sets = {k: 'phrases' if rows[k].get('round') == 'p5' else 'words' for k in ids}
    print(f'dev items {len(ids)} (words {sum(v == "words" for v in sets.values())}, phrases {sum(v == "phrases" for v in sets.values())}) '
          f'of {sum(1 for k in z.files if k != "vocab")} held-out', flush=True)
    grid = [(0.0, 0.0)] + list(itertools.product([0.3, 0.5, 0.8, 1.2, 1.6, 2.0], [0.0, 0.5, 1.0, 1.5]))
    res = []
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.logits, a.lm)) as ex:
        for alpha, beta, err in ex.map(run, [(al, be, ids, refs, sets) for al, be in grid]):
            m = (err['words'] + err['phrases']) / 2; res.append({'alpha': alpha, 'beta': beta, **err, 'mean': m})
            print(f'alpha {alpha} beta {beta}: words {err["words"]:.4f} phrases {err["phrases"]:.4f} mean {m:.4f}', flush=True)
    best = min(res[1:], key=lambda r: r['mean']); base = res[0]
    out = {'dev_items': len(ids), 'grid': res, 'greedy_equivalent': base, 'best': best}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1)
    print('BEST', json.dumps(best), 'vs no-LM beam', json.dumps(base))


if __name__ == '__main__':
    main()
