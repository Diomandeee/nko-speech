#!/usr/bin/env python3
"""Attested N'Ko lexicon from N'Ko Wikipedia: read each written N'Ko word back to untoned Latin Bambara, so a Latin
word can be mapped to how N'Ko is actually written (nasalization mark, vowel elision, tone marks).

Why: both reference conventions in our corpora (af and bam) are letter-by-letter transliterations. Wikipedia writes
kan as ߞߊ߲ (1,678x; ߞߊߣ 8x, ߞߊߒ 0x), elides repeated vowels (bolo = ߓߟߏ), and tone-marks ~80% of words.

  python3 nko_lexicon.py build  --words nqowiki_words.json --out lexicon.json
  python3 nko_lexicon.py cover  --lexicon lexicon.json --latin <jsonl with a 'latin' field> [--field latin]
"""
import argparse, collections, json, re

V = {'ߊ': 'a', 'ߋ': 'e', 'ߌ': 'i', 'ߍ': 'ɛ', 'ߎ': 'u', 'ߏ': 'o', 'ߐ': 'ɔ'}
C = {'ߓ': 'b', 'ߔ': 'p', 'ߕ': 't', 'ߖ': 'j', 'ߗ': 'c', 'ߘ': 'd', 'ߙ': 'r', 'ߚ': 'rr', 'ߛ': 's', 'ߜ': 'gb', 'ߝ': 'f',
     'ߞ': 'k', 'ߟ': 'l', 'ߠ': 'n', 'ߡ': 'm', 'ߢ': 'ɲ', 'ߣ': 'n', 'ߤ': 'h', 'ߥ': 'w', 'ߦ': 'y', 'ߒ': 'n'}
DOT = '߭'      # on a consonant it modifies the letter (ߜ߭ = g); on a vowel it is a short rising tone
DOTTED = {'ߜ': 'g', 'ߛ': 'z', 'ߖ': 'z', 'ߕ': 'z', 'ߗ': 'z', 'ߞ': 'kh', 'ߘ': 'z', 'ߙ': 'gh', 'ߤ': 'h'}
NAS = '߲'                                     # combining nasalization mark
LONG = set('߮߯߰߱')              # long tones: the vowel is doubled
DROP = set('߫߬߳ߴߵߺ')  # short tones, elision apostrophes, lajanyalan
LATIN_WORD = re.compile(r"[a-zɛɔɲŋ]+")


def romanize(w):
    """Written N'Ko word -> untoned Latin: long tones double the vowel, ߲ = n, the dot marks modified consonants, and
    elided vowels are restored (a consonant directly followed by another consonant borrows the next syllable's
    vowel). Returns None for words with letters outside the map."""
    toks = []                                       # (kind, latin) with marks folded into their base letter
    for x in w:
        if x in V: toks.append(['v', V[x]])
        elif x in C: toks.append(['c', C[x], x])
        elif x == NAS: toks.append(['n', 'n'])
        elif x == DOT and toks and toks[-1][0] == 'c' and toks[-1][2] in DOTTED: toks[-1][1] = DOTTED[toks[-1][2]]
        elif x in LONG and toks and toks[-1][0] == 'v': toks[-1][1] *= 2
        elif x in LONG or x in DROP or x == DOT: continue
        else: return None
    out = []
    for i, t in enumerate(toks):
        out.append(t[1])
        if t[0] == 'c' and t[2] != 'ߒ' and i + 1 < len(toks) and toks[i + 1][0] == 'c':
            out.append(next((u[1][0] for u in toks[i + 2:] if u[0] == 'v'), ''))
    return ''.join(out)


VG = re.compile(r'([aeiouɛɔ])g\1')


def latin_variants(w):
    """Latin spellings to look up, in order, with the extra N'Ko words they produce. Latin Bambara writes an
    intervocalic g between identical vowels where N'Ko writes a long vowel (sigi = ߛߌ߰, dugu = ߘߎ߱), and attaches the
    plural (denw, anw, ninnu) where N'Ko writes a separate ߟߎ߬ / ߠߎ߬ (after a nasal)."""
    yield w, []
    if VG.search(w): yield VG.sub(r'\1\1', w), []
    for stem, plural in ((w[:-1], 'lu') if w.endswith('w') and len(w) > 2 else (None, None),
                         (w[:-2], 'lu') if re.search(r'(nnu|nu|lu)$', w) and len(w) > 4 else (None, None)):
        if not stem: continue
        stem = stem[:-1] if w.endswith(('nnu', 'nu')) and stem.endswith('n') and not stem.endswith('in') else stem
        for s in (stem, VG.sub(r'\1\1', stem)):
            yield s, ['ߠߎ߬' if s.endswith('n') else 'ߟߎ߬']


def lookup(lex, w):
    """Most frequent attested N'Ko spelling for a Latin word (with any split-off plural), or None."""
    for key, extra in latin_variants(w):
        if key in lex: return ' '.join([lex[key][0][0]] + extra)
    return None


def cmd_build(a):
    idx = collections.defaultdict(collections.Counter)
    for w, n in json.load(open(a.words, encoding='utf-8')):
        r = romanize(w)
        if r: idx[r][w] += n
    json.dump({k: v.most_common() for k, v in idx.items()}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    print('latin keys', len(idx))
    for k in ('bolo', 'fana', 'kan', 'ni', 'bɛ', 'mɔgɔ', 'ka', 'la', 'ye', 'jamana', 'sariya', 'ko'):
        print(' ', k, idx[k].most_common(3) if k in idx else None)


def cmd_cover(a):
    lex = json.load(open(a.lexicon, encoding='utf-8')); tok = collections.Counter()
    for l in open(a.latin, encoding='utf-8'):
        tok.update(LATIN_WORD.findall(json.loads(l)[a.field].lower()))
    hit = {w: lookup(lex, w) for w in tok}
    tot = sum(tok.values()); cov = sum(n for w, n in tok.items() if hit[w])
    print(f'token coverage {100 * cov / tot:.1f}% of {tot}, type coverage '
          f'{100 * sum(1 for w in tok if hit[w]) / len(tok):.1f}% of {len(tok)} types')
    print('samples', [(w, hit[w]) for w in ('sigi', 'dugu', 'denw', 'ninnu', 'mɔgɔw', 'jamana', 'bolo') if w in hit])
    print('top uncovered', [w for w, _ in tok.most_common(500) if not hit[w]][:40])
    amb = [(w, len(lex[w])) for w, _ in tok.most_common(200) if w in lex and len(lex[w]) > 1]
    print('frequent words with several written forms (tone/homograph ambiguity):', amb[:20])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    b = s.add_parser('build'); b.add_argument('--words'); b.add_argument('--out')
    c = s.add_parser('cover'); c.add_argument('--lexicon'); c.add_argument('--latin'); c.add_argument('--field', default='latin')
    a = p.parse_args(); {'build': cmd_build, 'cover': cmd_cover}[a.cmd](a)
