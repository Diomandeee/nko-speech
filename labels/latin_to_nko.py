#!/usr/bin/env python3
"""Latin Bambara -> canonical untoned N'Ko, the ASR target (see R1-FINDINGS.md).

Canonical form = valid N'Ko orthography without the tone layer:
  - nasal vowel = vowel + ߲ (kan -> ߞߊ߲); syllabic n = ߒ; n before a vowel = ߣ, but ߠ right after a nasal (kunna -> ߞߎ߲ߠߊ)
  - long vowel = vowel + ߯ (one neutral length mark; the tone layer picks the long tone): aa, and Latin VgV with
    identical vowels (sigi -> ߛߌ߯, dugu -> ߘߎ߯)
  - plural written as a separate word: -w / -nu / -lu -> ߟߎ, ߠߎ after a nasal (denw -> ߘߋ߲ ߠߎ)
  - postposition la/na after a nasal-final word -> ߠߊ
  - g = ߜ߭, gb = ߜ, all vowels written in full (gbarali elision depends on tone, so it belongs to the tone layer)
  - elided words (k'a, t'a) joined with ߴ

  python3 latin_to_nko.py convert "a bɛ kan sigi la" [--lexicon lexicon.json]   # attested spelling first, rules after
  python3 latin_to_nko.py validate --lexicon lexicon.json      # agreement with attested Wikipedia spellings
"""
import argparse, collections, json, re, sys, unicodedata

VOW = {'a': 'ߊ', 'e': 'ߋ', 'i': 'ߌ', 'ɛ': 'ߍ', 'u': 'ߎ', 'o': 'ߏ', 'ɔ': 'ߐ'}
CON = {'b': 'ߓ', 'p': 'ߔ', 't': 'ߕ', 'j': 'ߖ', 'c': 'ߗ', 'd': 'ߘ', 'r': 'ߙ', 's': 'ߛ', 'g': 'ߜ߭', 'f': 'ߝ',
       'k': 'ߞ', 'l': 'ߟ', 'm': 'ߡ', 'ɲ': 'ߢ', 'h': 'ߤ', 'w': 'ߥ', 'y': 'ߦ', 'z': 'ߖ߭', 'v': 'ߝ߭', 'x': 'ߞ߭', 'q': 'ߞ'}
NAS, LONG, JOIN = '߲', '߯', 'ߴ'
DIGITS = str.maketrans('0123456789', '߀߁߂߃߄߅߆߇߈߉')
VG = re.compile(r'([aeiouɛɔ])g\1')
WORD = re.compile(r"[a-zɛɔɲŋ0-9]+(?:'[a-zɛɔɲŋ]+)?")


def word_to_nko(w):
    """One Latin word (no apostrophe) -> canonical untoned N'Ko."""
    if w.isdigit(): return w.translate(DIGITS)
    w = VG.sub(r'\1\1', w.replace('ŋ', 'n'))
    out, i = [], 0
    while i < len(w):
        x = w[i]; nxt = w[i + 1] if i + 1 < len(w) else ''
        if x == 'g' and nxt == 'b': out.append('ߜ'); i += 2; continue
        if x in VOW:
            if out and out[-1] == VOW[x]: out.append(LONG)          # doubled vowel -> length mark
            elif not (out and out[-1] == LONG and out[-2] == VOW[x]): out.append(VOW[x])
        elif x == 'n':
            if nxt in VOW: out.append('ߠ' if out and out[-1] in (NAS, 'ߒ') else 'ߣ')   # n after a nasal = ߠ
            elif i and w[i - 1] in VOW: out.append(NAS)
            else: out.append('ߒ')
        elif x in CON: out.append(CON[x])
        i += 1
    return unicodedata.normalize('NFC', ''.join(out))      # NFC: ߲ (class 220) before ߯ (230), as tone/tone_tier.py


def split_plural(w):
    """Bambara attaches the plural; N'Ko writes it as a separate word. Returns (stem, has_plural)."""
    if len(w) > 2 and w.endswith('w') and w[-2] in VOW or (len(w) > 3 and w.endswith('nw')): return w[:-1], True
    return w, False


def load_attested(lexicon_path, min_share=0.8):
    """Latin key -> (canonical attested form, token count), kept only when Wikipedia agrees with itself (>= min_share
    of the word's tokens canonicalize to the same form) and the key is 3+ letters (short function words depend on
    context)."""
    out = {}
    for key, forms in json.load(open(lexicon_path, encoding='utf-8')).items():
        if len(key) < 3 or not re.fullmatch(r'[a-zɛɔɲ]+', key): continue
        votes = collections.Counter()
        for f, n in forms: votes[canonical_nko(f)] += n
        form, n = votes.most_common(1)[0]
        if n >= min_share * sum(votes.values()): out[key] = (form, n)
    return out


def attested_form(attested, w):
    """Best-attested canonical spelling for a Latin word. Lexicon keys come from reading N'Ko back to Latin, where a
    long vowel reads as a doubled vowel: mɔgɔ is mostly written ߡߐ߰ (key mɔɔ, 3,425 tokens) and only rarely with a
    literal g (key mɔgɔ, 18). So both keys are looked up and the one with more tokens wins."""
    hits = [attested[k] for k in dict.fromkeys((w, VG.sub(r'\1\1', w))) if k in attested]
    return max(hits, key=lambda h: h[1])[0] if hits else None


def convert(text, attested=None):
    attested = attested or {}
    words, prev_nasal = [], False
    for tok in WORD.findall(text.lower()):
        if "'" in tok:                                              # k'a, t'a: elision, joined with ߴ
            a, b = tok.split("'", 1); n = word_to_nko(a) + JOIN + word_to_nko(b); words.append(n)
            prev_nasal = n.endswith((NAS, 'ߒ')); continue
        if tok in ('la', 'na') and prev_nasal: words.append('ߠߊ'); prev_nasal = False; continue
        stem, pl = split_plural(tok); n = attested_form(attested, stem) or word_to_nko(stem); words.append(n)
        if pl: words.append('ߠߎ' if n.endswith((NAS, 'ߒ')) else 'ߟߎ')
        prev_nasal = (words[-1].endswith((NAS, 'ߒ')))
    return ' '.join(words)


# ---- canonicalizing attested Wikipedia spellings, for validation ----
NKO_V = set('ߊߋߌߍߎߏߐ'); NKO_C = set('ߓߔߕߖߗߘߙߚߛߜߝߞߟߠߡߢߣߤߥߦ')
SHORT = set('߫߬'); LONGS = set('߮߯߰߱'); DOT = '߭'


def canonical_nko(w):
    """Attested word -> canonical untoned form: short tones dropped, long tones -> ߯, gbarali vowels restored
    (a consonant directly followed by another consonant takes the next syllable's vowel)."""
    t = []
    for x in w:
        if x in SHORT: continue
        if x in LONGS: t.append(LONG); continue
        if x == DOT:
            if t and t[-1] in NKO_C: t[-1] += DOT
            continue
        if x in '߳ߴߵߺ': continue
        t.append(x)
    out = []
    for i, x in enumerate(t):
        out.append(x)
        if x[0] in NKO_C and i + 1 < len(t) and t[i + 1][0] in NKO_C:
            out.append(next((y for y in t[i + 2:] if y in NKO_V), ''))
    return unicodedata.normalize('NFC', ''.join(out))


INV = {**{v: k for k, v in VOW.items()}, **{v: k for k, v in CON.items() if k not in ('q', 'g', 'z', 'v', 'x')},
       'ߜ': 'gb', 'ߒ': 'n', 'ߣ': 'n', 'ߠ': 'n', 'ߚ': 'r'}
INV_DOT = {'ߜ': 'g', 'ߖ': 'z', 'ߝ': 'v', 'ߞ': 'x', 'ߕ': 'c', 'ߛ': 's', 'ߘ': 'd', 'ߗ': 'c'}


def nko_to_latin(w, limit=8):
    """Attested (toned) N'Ko word -> the Latin Bambara spellings it can stand for, most likely first, for matching
    against a Latin acoustic model (tone/teacher/spot.py). Inverse of word_to_nko up to its ambiguities: the length
    mark is aa or aga (VgV), ߲ is n or nothing. Returns [] for a word with characters outside the mapping."""
    parts, prev = [[]], ''
    for x in canonical_nko(w):
        if x == DOT and prev in INV_DOT: parts[-1] = [INV_DOT[prev]]
        elif x in INV: parts.append([INV[x]])
        elif x == NAS: parts.append(['n', ''])           # n, or assimilated (karan-mɔgɔ = karamɔgɔ)
        elif x == LONG:
            v = next((y for y in reversed(parts) if y and y[0] in VOW), None)
            if not v: return []
            parts.append([v[0], 'g' + v[0], ''])
        else: return []
        prev = x
    out = ['']
    for p in parts[1:]:
        out = [o + q for o in out for q in p][:limit * 3]
    return list(dict.fromkeys(out))[:limit]


def cmd_validate(a):
    lex = json.load(open(a.lexicon, encoding='utf-8'))
    ok = tot = 0; bad = collections.Counter(); ex = []
    for key, forms in lex.items():
        if not re.fullmatch(r'[a-zɛɔɲ]+', key): continue
        n = sum(c for _, c in forms); ref = canonical_nko(forms[0][0]); hyp = word_to_nko(key)
        tot += n
        if hyp == ref: ok += n
        else:
            bad[(key, hyp, ref)] += n
    print(f'rule agreement with attested spellings (canonicalized, token-weighted): {100 * ok / tot:.2f}% of {tot}')
    for (k, h, r), n in bad.most_common(a.show): print(f'  {n:6d}  {k:14s} rule {h}   attested {r}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    c = s.add_parser('convert'); c.add_argument('text'); c.add_argument('--lexicon', default='')
    v = s.add_parser('validate'); v.add_argument('--lexicon'); v.add_argument('--show', type=int, default=30)
    a = p.parse_args()
    if a.cmd == 'convert': print(convert(a.text, load_attested(a.lexicon) if a.lexicon else None))
    else: cmd_validate(a)
