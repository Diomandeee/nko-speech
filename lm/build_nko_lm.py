#!/usr/bin/env python3
"""N'Ko word LMs over the segment tier (canonical untoned N'Ko), R1-d in docs/PLAN.md.

  conv   KN3 trigram over labels/convert_corpus.py output: the same conversational text as the pilot's lm_plus2
  wide   conv + written N'Ko (Wikipedia, nicolingua; tone/tagger.py train split) projected to the segment tier

Never pass N'Ko through lm_decode.norm_text: it keeps only \\w characters and would delete ߲ and ߯ (combining marks).
Leakage guard on the N'Ko side too: lines sharing a word 5-gram with the tune or dev N'Ko references are dropped.
Reports perplexity and OOV rate on eval/tune_nko.jsonl and eval/dev_nko.jsonl (nko_canonical).

  python3 build_nko_lm.py --corpus nko_corpus.jsonl --written train.txt --refs tune_nko.jsonl dev_nko.jsonl --out-dir lm/
"""
import argparse, json, math, pickle, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'tone')]
from lm_decode import KN3
import tone_tier as T

KEEP = T.TBU | T.CONS | {T.NAS, T.NEUTRAL_LONG, T.DOT, '߳'} | set('߀߁߂߃߄߅߆߇߈߉')


def words_of(nko):
    """Segment-tier N'Ko line -> word list: N'Ko letters, digits and segment marks only, NFC."""
    out = []
    for w in T.nfc(nko).split():
        w = ''.join(ch for ch in w if ch in KEEP)
        if w: out.append(w)
    return out


def written_to_segment(line):
    return [T.decompose(w)[0] for w in line.split()]


def grams5(ws): return {tuple(ws[i:i + 5]) for i in range(len(ws) - 4)}


def ppl(lm, sents):
    lp = n = oov = 0
    for s in sents:
        a, b = '<s>', '<s>'
        for w in s + ['</s>']:
            lp += lm.logp(a, b, w); n += 1; oov += w != '</s>' and w not in lm.vocab; a, b = b, w
    return round(math.exp(-lp / n), 2), round(100 * oov / max(1, n - len(sents)), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus'); p.add_argument('--written'); p.add_argument('--refs', nargs='+'); p.add_argument('--out-dir')
    a = p.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    refs = {Path(r).stem: [words_of(json.loads(l)['nko_canonical']) for l in open(r, encoding='utf-8')] for r in a.refs}
    guard = set().union(*(grams5(s) for rs in refs.values() for s in rs))
    rep = {}
    conv, drop = [], 0
    for l in open(a.corpus, encoding='utf-8'):
        ws = words_of(json.loads(l)['nko'])
        if not ws: continue
        if grams5(ws) & guard: drop += 1; continue
        conv.append(ws)
    written, wdrop = [], 0
    for l in open(a.written, encoding='utf-8'):
        ws = words_of(' '.join(written_to_segment(l.strip())))
        if not ws: continue
        if grams5(ws) & guard: wdrop += 1; continue
        written.append(ws)
    rep['sentences'] = {'conv': len(conv), 'conv_leak_dropped': drop, 'written': len(written), 'written_leak_dropped': wdrop}
    for name, sents in (('conv', conv), ('wide', conv + written)):
        lm = KN3(sents); lm.cache = {}
        rep[name] = {'tokens': sum(map(len, sents)), 'vocab': len(lm.vocab), 'trigrams': len(lm.tri)}
        for r, s in refs.items():
            pp, oov = ppl(lm, s); rep[name][r] = {'ppl': pp, 'oov_pct': oov}
        lm.cache = {}; pickle.dump(lm, open(out / f'nko_lm_{name}.pkl', 'wb'))
        print(name, rep[name], flush=True)
    json.dump(rep, open(out / 'nko_lm_report.json', 'w'), indent=1, ensure_ascii=False); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
