#!/usr/bin/env python3
"""E2 in tone/EVAL.md: is the text tone tier audible in our speech? No annotation, no OCR.

For each utterance of a human-labelled eval set:
  1. Latin reference -> segment-tier N'Ko word by word (labels/latin_to_nko.word_to_nko), and for every TBU the Latin
     characters it came from (latin_tbus, checked against the converter's own output).
  2. The tone tagger (tone/tagger.py) predicts a label and probability for every TBU from text alone.
  3. CTC Viterbi forced alignment of the Latin reference on T1's exported log-probs (40 ms frames) gives each TBU a
     syllable span: from its onset consonant (or vowel) to the next syllable's onset.
  4. F0 (Praat autocorrelation via parselmouth, 10 ms) in semitones re the utterance median, with the utterance's linear
     declination removed; each TBU gets the mean over its voiced frames.
Metrics: AUC of TBU F0 separating tagger-high (߫ ߯) from tagger-low (߬ ߰) at a confidence threshold, a within-utterance
label-shuffle control, a bootstrap CI over utterances, and local contrast accuracy (adjacent high/low TBU pairs whose
F0 moves the predicted way; declination-free). Per-label F0 means are reported for every label, unmarked included.

  python3 pitch_evidence.py run --set dev --refs dev_refs.jsonl --logits dev_logits.npz --ckpt tagger.pt --out e2/
  python3 pitch_evidence.py run --set tune --refs tune_index.jsonl ...
"""
import argparse, collections, io, json, os, random, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'labels'))
import tone_tier as T
import latin_to_nko as L2N

FRAME = 0.04
HIGH, LOW = {'߫', '߯'}, {'߬', '߰'}
KUNKADO = os.path.expanduser('~/.cache/huggingface/hub/datasets--RobotsMali--kunkado/snapshots/'
                             'be43c51b54962c4083b3350913d12e9317d9a46b/human-reviewed/test-{}-of-00002.parquet')


# ---- Latin -> TBUs with character indices -------------------------------------------------------------------------
def latin_tbus(w):
    """Latin word -> [(N'Ko vowel or ߒ, [Latin char indices])], mirroring latin_to_nko.word_to_nko step by step."""
    w = w.replace('ŋ', 'n')
    chars = [(c, [i]) for i, c in enumerate(w)]
    merged, i = [], 0                                         # VgV with identical vowels -> long vowel (regex semantics)
    while i < len(chars):
        if (i + 2 < len(chars) and chars[i][0] in L2N.VOW and chars[i + 1][0] == 'g' and chars[i + 2][0] == chars[i][0]):
            merged += [chars[i], (chars[i][0], chars[i + 1][1] + chars[i + 2][1])]; i += 3; continue
        merged.append(chars[i]); i += 1
    out, tb, j = [], [], 0                                    # out mirrors word_to_nko's output tokens
    while j < len(merged):
        x, idx = merged[j]; nxt = merged[j + 1][0] if j + 1 < len(merged) else ''
        if x == 'g' and nxt == 'b': out.append('ߜ'); j += 2; continue
        if x in L2N.VOW:
            v = L2N.VOW[x]
            if out and out[-1] == v: out.append(L2N.LONG); tb[-1][1].extend(idx)
            elif out and out[-1] == L2N.LONG and out[-2] == v: tb[-1][1].extend(idx)
            else: out.append(v); tb.append((v, list(idx)))
        elif x == 'n':
            if nxt in L2N.VOW: out.append('ߠ' if out and out[-1] in (L2N.NAS, 'ߒ') else 'ߣ')
            elif j and merged[j - 1][0] in L2N.VOW: out.append(L2N.NAS); tb[-1][1].extend(idx)
            else: out.append('ߒ'); tb.append(('ߒ', list(idx)))
        elif x in L2N.CON: out.append(L2N.CON[x])
        j += 1
    return tb


def word_seg(w):
    return T.nfc(L2N.word_to_nko(w))


def check_tbus(w):
    """latin_tbus agrees with the converter: same TBU letters in the same order."""
    tb = latin_tbus(w); seg = word_seg(w)
    return [v for v, _ in tb] == [u[0] for u in T.seg_units(seg) if u[0] in T.TBU]


# ---- CTC forced alignment ----------------------------------------------------------------------------------------
def ctc_align(lp, tgt):
    """lp: (T, C) log-probs, blank = 0; tgt: list of label ids (>= 1). Returns the first frame of each target, or None."""
    if not tgt or lp.shape[0] < len(tgt): return None
    Tn, S = lp.shape[0], 2 * len(tgt) + 1
    ext = [0] * S
    for k, t in enumerate(tgt): ext[2 * k + 1] = t
    NEG = -1e30; a = np.full(S, NEG); a[0] = lp[0, 0]
    if S > 1: a[1] = lp[0, ext[1]]
    bp = np.zeros((Tn, S), dtype=np.int8)
    ext_a = np.array(ext)
    skip_ok = np.zeros(S, dtype=bool)
    for s in range(2, S): skip_ok[s] = ext[s] != 0 and ext[s] != ext[s - 2]
    for t in range(1, Tn):
        c0 = a; c1 = np.concatenate([[NEG], a[:-1]]); c2 = np.concatenate([[NEG, NEG], a[:-2]])
        c2 = np.where(skip_ok, c2, NEG)
        stack = np.stack([c0, c1, c2]); best = stack.argmax(0)
        a = stack[best, np.arange(S)] + lp[t, ext_a]; bp[t] = best
    end = S - 1 if S == 1 or a[S - 1] >= a[S - 2] else S - 2
    if a[end] < -1e29: return None
    path = [0] * Tn; s = end
    for t in range(Tn - 1, -1, -1):
        path[t] = s; s -= int(bp[t, s])
    first = [None] * len(tgt)
    for t, s in enumerate(path):
        if s % 2 == 1 and first[s // 2] is None: first[s // 2] = t
    return first if all(f is not None for f in first) else None


# ---- audio + pitch -----------------------------------------------------------------------------------------------
def load_audio(src, row):
    import pyarrow.parquet as pq, soundfile as sf
    pf = pq.ParquetFile(src); off = 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        if row < off + n:
            cell = pf.read_row_group(g, columns=['audio']).column(0)[row - off].as_py()
            w, sr = sf.read(io.BytesIO(cell['bytes'] if isinstance(cell, dict) else cell), dtype='float32', always_2d=True)
            return w.mean(1), sr
        off += n
    raise IndexError(row)


def f0_track(w, sr):
    import parselmouth
    p = parselmouth.Sound(w.astype(np.float64), sampling_frequency=sr).to_pitch_ac(time_step=0.01, pitch_floor=60,
                                                                                     pitch_ceiling=450)
    return np.array(p.xs()), p.selected_array['frequency']


def normalize_f0(t, f):
    """semitones re the utterance median, linear declination removed; NaN where unvoiced or an octave jump."""
    v = f > 0
    if v.sum() < 10: return None
    st = np.full_like(f, np.nan); st[v] = 12 * np.log2(f[v] / np.median(f[v]))
    st[np.abs(st) > 12] = np.nan
    ok = ~np.isnan(st)
    if ok.sum() < 10: return None
    k, b = np.polyfit(t[ok], st[ok], 1)
    return st - (k * t + b)


# ---- metrics -----------------------------------------------------------------------------------------------------
def auc(pos, neg):
    if not pos or not neg: return None
    x = np.concatenate([pos, neg]); r = x.argsort().argsort().astype(float) + 1
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)       # average ranks for ties
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(recs, thr, rng, reps=200):
    by = collections.defaultdict(list)
    for r in recs: by[r['utt']].append(r)
    def hl(rs, key='label'):
        h = [r['f0'] for r in rs if r[key] in HIGH and r['p'] >= thr]; l = [r['f0'] for r in rs if r[key] in LOW and r['p'] >= thr]
        return h, l
    h, l = hl(recs); out = {'thr': thr, 'n_high': len(h), 'n_low': len(l), 'auc': auc(h, l)}
    utts = list(by)
    boots = []
    for _ in range(reps):
        rs = [r for u in rng.choices(utts, k=len(utts)) for r in by[u]]; a = auc(*hl(rs))
        if a is not None: boots.append(a)
    out['auc_ci95'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
    sh = []
    for _ in range(50):
        rs = []
        for u in utts:
            labs = [r['label'] for r in by[u]]; rng.shuffle(labs)
            rs += [dict(r, shuf=lab) for r, lab in zip(by[u], labs)]
        a = auc(*hl(rs, 'shuf'))
        if a is not None: sh.append(a)
    out['shuffled_auc'] = float(np.mean(sh)) if sh else None
    ok = n = 0                                              # adjacent confident high/low pairs within an utterance
    for u in utts:
        rs = by[u]
        for x, y in zip(rs, rs[1:]):
            if x['p'] < thr or y['p'] < thr: continue
            if x['label'] in HIGH and y['label'] in LOW: n += 1; ok += x['f0'] > y['f0']
            elif x['label'] in LOW and y['label'] in HIGH: n += 1; ok += x['f0'] < y['f0']
    out['contrast_pairs'] = n; out['contrast_acc'] = round(100 * ok / n, 2) if n else None
    return out


# ---- run ---------------------------------------------------------------------------------------------------------
def rows_for(set_name, refs):
    rows = [json.loads(l) for l in open(refs, encoding='utf-8')]
    for r in rows:
        if set_name == 'dev':
            _, shard, row = r['id'].split('_'); r['src'] = KUNKADO.format(shard); r['row'] = int(row)
        else:
            r['src'] = os.path.expanduser('~/.cache/huggingface/hub/' + r['src'].split('/hub/', 1)[1])
    return rows


def cmd_run(a):
    import tagger as TG
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.logits, allow_pickle=True); vocab = list(z['vocab']); vid = {c: i + 1 for i, c in enumerate(vocab)}
    model, cid, lv = TG.load_tagger(a.ckpt)
    rows = rows_for(a.set, a.refs)[:a.limit or None]
    skip = collections.Counter(); recs = []
    for n_utt, r in enumerate(rows):
        la = r['latin'].strip(); key = 'l_' + r['id']
        if key not in z.files: skip['no_logits'] += 1; continue
        if any(c not in vid for c in la): skip['oov_char'] += 1; continue
        words = la.split(' '); segs = [word_seg(w) for w in words]
        preds = TG.predict_seg(model, [' '.join(segs)], cid, lv, 'cpu')[0]
        lg = z[key].astype(np.float32); lp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
        first = ctc_align(lp, [vid[c] for c in la])
        if first is None: skip['align_fail'] += 1; continue
        try: w, sr = load_audio(r['src'], r['row'])
        except Exception as e: skip['audio:' + type(e).__name__] += 1; continue
        t, f = f0_track(w, sr); st = normalize_f0(t, f)
        if st is None: skip['unvoiced'] += 1; continue
        off = k = 0; utt = []
        for wi, (wd, sg) in enumerate(zip(words, segs)):
            nt = T.tbu_count(sg); wp = preds[k:k + nt]; k += nt
            tb = latin_tbus(wd)
            if [v for v, _ in tb] != [u[0] for u in T.seg_units(sg) if u[0] in T.TBU]:
                skip['tbu_mismatch_words'] += 1; off += len(wd) + 1; continue
            for ti, ((v, idx), (lab, probs)) in enumerate(zip(tb, wp)):
                # syllable span: from this syllable's onset (the character after the previous nucleus, or the word's
                # first character) to the next syllable's onset (or the character after the word)
                c0 = off + (tb[ti - 1][1][-1] + 1 if ti else 0)
                c1 = off + idx[-1] + 1
                s0 = first[c0] * FRAME
                s1 = (first[c1] * FRAME) if c1 < len(first) else len(w) / sr
                s1 = min(max(s1, s0 + FRAME), s0 + 0.5)
                m = (t >= s0) & (t < s1) & ~np.isnan(st)
                if m.sum() < 2: skip['tbu_unvoiced'] += 1; continue
                utt.append({'utt': r['id'], 'word': wd, 'wi': wi, 'ti': ti, 'tbu': v, 'label': lab,
                            'p': round(max(probs), 4), 'f0': round(float(st[m].mean()), 3), 'start': round(s0, 3),
                            'end': round(s1, 3), 'voiced': int(m.sum())})
            off += len(wd) + 1
        recs += utt
        if (n_utt + 1) % 100 == 0: print(f'{n_utt + 1}/{len(rows)} utterances, {len(recs)} TBUs', flush=True)
    with open(out / f'{a.set}_tbus.jsonl', 'w', encoding='utf-8') as fh:
        for x in recs: fh.write(json.dumps(x, ensure_ascii=False) + '\n')
    rng = random.Random(0)
    per = collections.defaultdict(list)
    for x in recs: per[x['label']].append(x['f0'])
    res = {'set': a.set, 'utterances': len(rows), 'tbus': len(recs), 'skips': dict(skip),
           'per_label': {(k or 'none'): {'n': len(v), 'mean_st': round(float(np.mean(v)), 3), 'sd': round(float(np.std(v)), 3)}
                         for k, v in sorted(per.items(), key=lambda kv: -len(kv[1]))},
           'at_thr': [metrics(recs, thr, rng) for thr in (0.0, 0.8, 0.95)]}
    json.dump(res, open(out / f'{a.set}_e2.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_check(a):
    """latin_tbus vs the converter on every word of a jsonl with a 'latin' field."""
    c = collections.Counter(); bad = collections.Counter()
    for l in open(a.refs, encoding='utf-8'):
        for w in json.loads(l)['latin'].split():
            ok = check_tbus(w); c[ok] += 1
            if not ok: bad[w] += 1
    print(f'agree {c[True]} / {c[True] + c[False]}', bad.most_common(10))


def cmd_analyze(a):
    """Exploratory breakdowns of a run's TBU records (not part of the E2 pass rule): contrast accuracy for adjacent
    high/low pairs inside one word vs across a word boundary, and AUC without each clip's last word (phrase-final
    lowering), on word-initial syllables only, and unmarked TBUs against high and low."""
    recs = [json.loads(l) for l in open(a.tbus, encoding='utf-8')]
    by = collections.defaultdict(list)
    for r in recs: by[r['utt']].append(r)
    out = {}
    for thr in (0.8, 0.95):
        c = collections.Counter()
        for rs in by.values():
            last_wi = max(r['wi'] for r in rs)
            for x, y in zip(rs, rs[1:]):
                if x['p'] < thr or y['p'] < thr: continue
                kind = 'within_word' if x['wi'] == y['wi'] else 'across_words'
                if x['label'] in HIGH and y['label'] in LOW: c[kind + '_n'] += 1; c[kind + '_ok'] += x['f0'] > y['f0']
                elif x['label'] in LOW and y['label'] in HIGH: c[kind + '_n'] += 1; c[kind + '_ok'] += x['f0'] < y['f0']
        nf = [r for rs in by.values() for r in rs if r['wi'] < max(q['wi'] for q in rs) and r['p'] >= thr]
        wi0 = [r for r in recs if r['ti'] == 0 and r['p'] >= thr]
        out[f'thr{thr}'] = {
            'within_word': {'pairs': c['within_word_n'], 'acc': round(100 * c['within_word_ok'] / max(c['within_word_n'], 1), 2)},
            'across_words': {'pairs': c['across_words_n'], 'acc': round(100 * c['across_words_ok'] / max(c['across_words_n'], 1), 2)},
            'auc_without_last_word': auc([r['f0'] for r in nf if r['label'] in HIGH], [r['f0'] for r in nf if r['label'] in LOW]),
            'auc_word_initial': auc([r['f0'] for r in wi0 if r['label'] in HIGH], [r['f0'] for r in wi0 if r['label'] in LOW]),
            # what an unmarked TBU sounds like (tone/EVAL.md: 'none' is its own class): F0 of none vs high and vs low
            'auc_none_vs_low': auc([r['f0'] for r in recs if r['label'] == '' and r['p'] >= thr],
                                   [r['f0'] for r in recs if r['label'] in LOW and r['p'] >= thr]),
            'auc_high_vs_none': auc([r['f0'] for r in recs if r['label'] in HIGH and r['p'] >= thr],
                                    [r['f0'] for r in recs if r['label'] == '' and r['p'] >= thr])}
    print(json.dumps(out, indent=1)); json.dump(out, open(a.tbus.replace('_tbus.jsonl', '_explore.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('run')
    for k in ('set', 'refs', 'logits', 'ckpt', 'out'): x.add_argument('--' + k)
    x.add_argument('--limit', type=int, default=0)
    x = s.add_parser('check'); x.add_argument('--refs')
    x = s.add_parser('analyze'); x.add_argument('--tbus')
    a = p.parse_args(); {'run': cmd_run, 'check': cmd_check, 'analyze': cmd_analyze}[a.cmd](a)
