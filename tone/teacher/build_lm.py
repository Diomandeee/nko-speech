#!/usr/bin/env python3
"""Toned N'Ko character n-gram LM for decoding (PREREG-r6a.md): order-N counts with absolute-discount interpolated
backoff over nicolingua-0005-nqo text + written_lexicon.txt. Text is written_norm per word, words joined by ' ',
sentence boundary = '\\n' -> start symbol. Saved as a pickle {order, counts: {ctx: {ch: n}}, vocab}.

  python3 build_lm.py --text nicolingua/*.nqo_Nkoo --lexicon written_lexicon.txt --order 6 --out train-toned/lm/nko_char6.pkl
"""
import argparse, collections, glob, os, pickle, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tone_tier as T

NKO_WORD = re.compile(r'[ߊ-ߵ]+'); BOS = '\x02'; MARKS = set('߫߬߭߮߯߰߱߳')
STRIP = False


def norm_word(w):
    w = T.written_norm(w)
    return ''.join(c for c in w if c not in MARKS) if STRIP else w


def sentences(paths):
    for p in paths:
        for line in open(p, encoding='utf-8', errors='ignore'):
            ws = [norm_word(w) for w in NKO_WORD.findall(line) if not re.search('[߀-߉]', w)]
            ws = [w for w in ws if w]
            if ws: yield ' '.join(ws)


class CharLM:
    def __init__(self, order=6, discount=0.75):
        self.order, self.d = order, discount; self.counts = [collections.defaultdict(collections.Counter) for _ in range(order)]; self.vocab = set()

    def add(self, s):
        s = BOS * (self.order - 1) + s + '\n'
        for i in range(self.order - 1, len(s)):
            ch = s[i]; self.vocab.add(ch)
            for n in range(self.order): self.counts[n][s[i - n:i]][ch] += 1

    def finalize(self):
        self.counts = [{k: dict(v) for k, v in c.items()} for c in self.counts]; self.vocab = sorted(self.vocab); self.V = len(self.vocab); return self


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--text', nargs='+'); ap.add_argument('--lexicon'); ap.add_argument('--order', type=int, default=6); ap.add_argument('--out'); ap.add_argument('--strip-marks', type=int, default=0)
    a = ap.parse_args(); global STRIP; STRIP = bool(a.strip_marks); lm = CharLM(a.order); n = 0
    for s in sentences(a.text): lm.add(s); n += 1
    if a.lexicon:
        for l in open(a.lexicon, encoding='utf-8'):
            w = norm_word(l.strip())
            if w: lm.add(w); n += 1
    lm.finalize(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pickle.dump({'order': lm.order, 'discount': lm.d, 'counts': lm.counts, 'vocab': lm.vocab}, open(a.out, 'wb'))
    print(f'LM order {lm.order}: {n} sentences/forms, {len(lm.counts[-1])} top-order contexts, vocab {lm.V}, {os.path.getsize(a.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
