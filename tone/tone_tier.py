#!/usr/bin/env python3
"""Two-tier N'Ko: written word <-> (segment tier, tone tier). See docs/PLAN.md "Tone in the core".

Segment tier (what the CTC model emits): letters, the nasalization mark ߲, one neutral length mark ߯ on long vowels,
ߜ߭-style consonant dots, and every vowel written in full (gbarali elision undone). Tone tier: one label per
tone-bearing unit (TBU = a vowel letter or syllabic ߒ) of the segment tier:
  ''        no mark written
  '߫' '߬' '߭'          short high / low / rising           (TBU has no ߯ in the segment tier)
  '߮' '߯' '߰' '߱'      long descending / high / low / rising (TBU has ߯ in the segment tier)
  '-'       vowel restored by the segment tier, elided (gbarali) in writing
  plus rare combinations (e.g. with ߳) kept verbatim, so compose(decompose(w)) == w exactly.
Both tiers are NFC (Unicode orders ߲, class 220, before the tone marks, class 230). The tone apostrophes ߴ ߵ and the
lajanyalan ߺ are dropped: an ASR system never emits them, and the word-joining rule owns elision across words.

  python3 tone_tier.py selftest
  python3 tone_tier.py inventory --words nqowiki_words.json --lines a.txt b.txt ... [--json out.json]
"""
import argparse, collections, json, sys, unicodedata

VOWELS = set('ߊߋߌߍߎߏߐ')
SYLN = 'ߒ'
TBU = VOWELS | {SYLN}
CONS = set(chr(c) for c in range(0x07D3, 0x07EB))            # ߓ .. ߪ
NAS, DOT, NEUTRAL_LONG, ELIDE = '߲', '߭', '߯', '-'
SHORT_T = set('߫߬߭')
LONG_T = set('߮߯߰߱')
TONE_MARKS = SHORT_T | LONG_T | {'߳'}
DROP = set('ߴߵߺ')
NKO = lambda ch: '߀' <= ch <= '߿'


def nfc(s): return unicodedata.normalize('NFC', s)


def units(word):
    """Written word -> list of [base, nasal, marks] units. A consonant dot (ߜ߭) stays in the base; any other mark
    attaches to the preceding unit (verbatim on a non-TBU, so nothing is lost). Marks before any letter are dropped
    (source typos; latin_to_nko.canonical_nko drops them too)."""
    out = []
    for ch in nfc(word):
        if ch in DROP: continue
        if unicodedata.combining(ch) and not out: continue
        if ch == NAS and out and out[-1][0] in TBU: out[-1][1] = True; continue
        if ch == DOT and out and out[-1][0][0] in CONS and not out[-1][2]: out[-1][0] += DOT; continue
        if unicodedata.combining(ch) and out: out[-1][2] += ch; continue
        out.append([ch, False, ''])
    return out


def decompose(word):
    """Written word -> (segment string, tone labels: one per TBU in the segment string, in order)."""
    us = units(word); seg, labs = [], []
    for i, (base, nasal, marks) in enumerate(us):
        if base in TBU:
            long_ = any(m in LONG_T for m in marks)
            seg.append(nfc(base + (NAS if nasal else '') + (NEUTRAL_LONG if long_ else ''))); labs.append(marks)
        else:
            seg.append(base + marks)
        # gbarali: a consonant followed directly by a consonant borrows the next syllable's vowel (written short)
        if base[0] in CONS and i + 1 < len(us) and us[i + 1][0][0] in CONS:
            nxt = next((u[0] for u in us[i + 2:] if u[0] in VOWELS), None)
            if nxt: seg.append(nxt); labs.append(ELIDE)
    return ''.join(seg), labs


def seg_units(seg):
    """Segment string -> list of [base, nasal, long] for TBUs, [text] for anything else (inverse of decompose's join)."""
    out = []
    for ch in nfc(seg):
        if ch == NAS and out and out[-1][0] in TBU: out[-1][1] = True; continue
        if ch == NEUTRAL_LONG and out and out[-1][0] in TBU: out[-1][2] = True; continue
        if ch == DOT and out and out[-1][0][0] in CONS: out[-1][0] += DOT; continue
        out.append([ch, False, False])
    return out


def compose(seg, labs):
    """(segment string, tone labels) -> written word. Raises ValueError when the label count or a long/short label does
    not fit the segment tier (a tagger must never produce those)."""
    out, k = [], 0
    for base, nasal, long_ in seg_units(seg):
        if base not in TBU: out.append(base); continue
        if k >= len(labs): raise ValueError('fewer labels than TBUs')
        lab = labs[k]; k += 1
        if lab == ELIDE: continue
        out.append(base + (NAS if nasal else '') + lab)
    if k != len(labs): raise ValueError('more labels than TBUs')
    return nfc(''.join(out))


def written_norm(w):
    """The written form compose() is expected to reproduce: NFC, apostrophes and lajanyalan removed."""
    return nfc(''.join(ch for ch in w if ch not in DROP))


def tbu_count(seg): return sum(1 for u in seg_units(seg) if u[0] in TBU)


def label_ok(seg_unit_long, lab):
    """Whether a label is consistent with the segment tier's length for that TBU."""
    if lab in ('', ELIDE): return True
    has_long = any(m in LONG_T for m in lab)
    return has_long == seg_unit_long


# ---- inventory ----------------------------------------------------------------------------------------------------
def word_stats(counter):
    """counter: Counter(written word -> count). Returns (stats, label histogram) over N'Ko words, weighted by count."""
    st = collections.Counter(); hist = collections.Counter()
    for w, n in counter.items():
        if not any(ch in TBU for ch in w): continue
        seg, labs = decompose(w)
        st['words'] += n; st['tbus'] += n * len(labs)
        real = [l for l in labs if l != ELIDE]
        st['tbu_written'] += n * len(real); st['tbu_marked'] += n * sum(1 for l in real if l)
        st['elided'] += n * (len(labs) - len(real))
        st['words_unmarked'] += n * (not any(real))
        for l in labs: hist[l] += n
        try: ok = compose(seg, labs) == written_norm(w)
        except ValueError: ok = False
        st['roundtrip_ok'] += n * ok
        st['apostrophe_words'] += n * any(ch in 'ߴߵ' for ch in w)
    return st, hist


def summarize(name, st, hist):
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return {'source': name, 'words': st['words'], 'tbus': st['tbus'],
            'tbu_marked_pct': pct(st['tbu_marked'], st['tbu_written']),
            'words_unmarked_pct': pct(st['words_unmarked'], st['words']),
            'elided_tbu_pct': pct(st['elided'], st['tbus']),
            'roundtrip_pct': pct(st['roundtrip_ok'], st['words']),
            'apostrophe_words_pct': pct(st['apostrophe_words'], st['words']),
            'labels': {(l or 'none').encode('unicode_escape').decode() if l not in ('', ELIDE) else (l or 'none'): n
                       for l, n in hist.most_common(16)}}


def line_words(path):
    c = collections.Counter(); lines = 0
    for ln in open(path, encoding='utf-8'):
        lines += 1
        for w in ln.split():
            w = ''.join(ch for ch in w if NKO(ch))
            if w: c[w] += 1
    return c, lines


def cmd_inventory(a):
    rows = []
    if a.words:
        c = collections.Counter({w: n for w, n in json.load(open(a.words, encoding='utf-8'))})
        st, h = word_stats(c); rows.append(summarize(a.words.split('/')[-1], st, h))
    for p in a.lines or []:
        c, n = line_words(p); st, h = word_stats(c); r = summarize(p.split('/')[-1], st, h); r['lines'] = n; rows.append(r)
    for r in rows: print(json.dumps(r, ensure_ascii=False))
    if a.json: json.dump(rows, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def selftest():
    cases = {
        'ߞߊ߲߬': ('ߞߊ߲', ['߬']),            # nasal + short low
        'ߓߟߏ߫': ('ߓߏߟߏ', ['-', '߫']),       # gbarali: bolo
        'ߛߌ߰': ('ߛߌ߯', ['߰']),             # long low -> neutral length in the segment tier
        'ߜ߭ߊ': ('ߜ߭ߊ', ['']),              # consonant dot stays on the consonant
        'ߒ߬': ('ߒ', ['߬']),                 # syllabic n carries tone
        'ߞߵߊ߬': ('ߞߊ', ['߬']),              # apostrophe dropped
    }
    for w, (seg, labs) in cases.items():
        got = decompose(w); assert got == (nfc(seg), labs), (w, got)
        assert compose(*got) == written_norm(w), (w, compose(*got))
    assert nfc('ߊ߲߯') == nfc('ߊ߲߯') == 'ߊ߲߯'                     # canonical order: nasal (220) before length (230)
    print('selftest ok')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    s.add_parser('selftest')
    i = s.add_parser('inventory'); i.add_argument('--words'); i.add_argument('--lines', nargs='*'); i.add_argument('--json')
    a = p.parse_args()
    selftest() if a.cmd == 'selftest' else cmd_inventory(a)
