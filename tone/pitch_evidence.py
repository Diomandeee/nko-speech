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
import argparse, collections, hashlib, io, json, os, random, re, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'labels'))
import tone_tier as T
import latin_to_nko as L2N

FRAME = 0.04
HIGH, LOW = {'߫', '߯'}, {'߬', '߰'}
HIGH_B = HIGH | {''}                                        # E2b/E2t: unmarked joins high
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


# ---- 20 ms aligner (E2b, E2t) ------------------------------------------------------------------------------------
MMS_FRAME, MMS_SR = 0.02, 16000
MMS_MAP = {'ɛ': 'e', 'ɔ': 'o', 'ɲ': 'n', 'ŋ': 'n'}         # one letter -> one label, so Latin indices stay valid


def mms_load():
    """torchaudio MMS_FA: wav2vec2 forced-alignment model, 20 ms frames, blank '-' = 0, 27 romanized letters."""
    import torch, torchaudio
    torch.set_num_threads(int(os.environ.get('E2_THREADS', '4')))
    b = torchaudio.pipelines.MMS_FA
    return b.get_model(with_star=False).eval(), b.get_dict(star=None)


def mms_ids(latin, d):
    """Latin letters (no spaces) -> MMS label ids, one per letter; None if a letter has no label."""
    out = [d.get(MMS_MAP.get(c, c), 0) for c in latin]
    return None if 0 in out else out


def mms_logprobs(model, w, sr):
    import torch, torchaudio
    x = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))[None]
    if sr != MMS_SR: x = torchaudio.functional.resample(x, sr, MMS_SR)
    with torch.inference_mode():
        return model(x)[0][0].log_softmax(-1).numpy()      # the bundle already emits log-probs; this is a no-op guard


def mms_first_frames(model, d, w, sr, la):
    """E2b: forced alignment of a whole Latin reference; first frame of every character of la (a space gets the first
    frame of the next letter, matching how cmd_run reads onsets). None if a letter is unmappable or alignment fails."""
    letters = [i for i, c in enumerate(la) if c != ' ']
    ids = mms_ids(''.join(la[i] for i in letters), d)
    if ids is None: return None
    f = ctc_align(mms_logprobs(model, w, sr), ids)
    if f is None: return None
    first = [None] * len(la)
    for i, fr in zip(letters, f): first[i] = fr
    for i in range(len(la) - 1, -1, -1):
        if first[i] is None: first[i] = first[i + 1] if i + 1 < len(la) else f[-1]
    return first


def kw_align(lp, tgt):
    """E2t: free-start, free-end CTC Viterbi of one word (tone/teacher/spot.py's keyword search, with a backtrace) on
    log-probs normalised by each frame's best class. Returns [(first, last) frame] per target letter, or None."""
    e = lp - lp.max(1, keepdims=True); Tn, L = len(e), len(tgt); S = 2 * L + 1
    if Tn < L: return None
    ext = np.zeros(S, np.int64); ext[1::2] = tgt
    skip = np.zeros(S, bool)
    for s in range(3, S, 2): skip[s] = ext[s] != ext[s - 2]
    NEG = -1e9; a = np.full(S, NEG); bp = np.zeros((Tn, S), np.int8)   # 0 stay, 1 from s-1, 2 from s-2, 3 word starts here
    best, bt = NEG, -1; ar = np.arange(S)
    for t in range(Tn):
        p1 = np.concatenate([[NEG], a[:-1]]); p2 = np.where(skip, np.concatenate([[NEG, NEG], a[:-2]]), NEG)
        st = np.stack([a, p1, p2]); k = st.argmax(0); m = st[k, ar]
        if m[1] < 0.0: m[1] = 0.0; k[1] = 3
        a = m + e[t, ext]; bp[t] = k
        if a[S - 2] > best: best, bt = a[S - 2], t
    if bt < 0: return None
    span, s = {}, S - 2
    for t in range(bt, -1, -1):
        if s % 2: j = s // 2; span[j] = (t, span[j][1] if j in span else t)
        k = int(bp[t, s])
        if k == 3: break
        s -= k
    return [span[j] for j in range(L)] if len(span) == L else None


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


def metrics(recs, thr, rng, reps=200, high=HIGH, boot_key='utt', shuffles=50):
    """high: the label set counted as high (E2: marked high only; E2b/E2t: marked high or unmarked).
    boot_key: the unit the CI resamples (E2/E2b: utterance; E2t: lesson). Shuffles and pairs stay within 'utt'."""
    by = collections.defaultdict(list); grp = collections.defaultdict(list)
    for r in recs: by[r['utt']].append(r); grp[r[boot_key]].append(r)
    def hl(rs, key='label'):
        h = [r['f0'] for r in rs if r[key] in high and r['p'] >= thr]; l = [r['f0'] for r in rs if r[key] in LOW and r['p'] >= thr]
        return h, l
    h, l = hl(recs); out = {'thr': thr, 'n_high': len(h), 'n_low': len(l), 'auc': auc(h, l)}
    utts = list(by); gs = list(grp)
    boots = []
    for _ in range(reps):
        rs = [r for g in rng.choices(gs, k=len(gs)) for r in grp[g]]; a = auc(*hl(rs))
        if a is not None: boots.append(a)
    out['auc_ci95'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None
    sh = []
    for _ in range(shuffles):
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
            if x['label'] in high and y['label'] in LOW: n += 1; ok += x['f0'] > y['f0']
            elif x['label'] in LOW and y['label'] in high: n += 1; ok += x['f0'] < y['f0']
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
    mms = mms_load() if a.aligner == 'mms' else None
    frame = MMS_FRAME if mms else FRAME
    rows = rows_for(a.set, a.refs)[:a.limit or None]
    skip = collections.Counter(); recs = []
    for n_utt, r in enumerate(rows):
        la = r['latin'].strip(); key = 'l_' + r['id']
        if key not in z.files: skip['no_logits'] += 1; continue
        if any(c not in vid for c in la): skip['oov_char'] += 1; continue
        words = la.split(' '); segs = [word_seg(w) for w in words]
        preds = TG.predict_seg(model, [' '.join(segs)], cid, lv, 'cpu')[0]
        try: w, sr = load_audio(r['src'], r['row'])
        except Exception as e: skip['audio:' + type(e).__name__] += 1; continue
        if mms: first = mms_first_frames(*mms, w, sr, la)
        else:
            lg = z[key].astype(np.float32); lp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
            first = ctc_align(lp, [vid[c] for c in la])
        if first is None: skip['align_fail'] += 1; continue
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
                s0 = first[c0] * frame
                s1 = (first[c1] * frame) if c1 < len(first) else len(w) / sr
                s1 = min(max(s1, s0 + frame), s0 + 0.5)
                m = (t >= s0) & (t < s1) & ~np.isnan(st)
                if m.sum() < 2: skip['tbu_unvoiced'] += 1; continue
                utt.append({'utt': r['id'], 'word': wd, 'wi': wi, 'ti': ti, 'tbu': v, 'label': lab,
                            'p': round(max(probs), 4), 'f0': round(float(st[m].mean()), 3), 'start': round(s0, 3),
                            'end': round(s1, 3), 'voiced': int(m.sum())})
            off += len(wd) + 1
        recs += utt
        if (n_utt + 1) % 100 == 0: print(f'{n_utt + 1}/{len(rows)} utterances, {len(recs)} TBUs', flush=True)
    tag = a.set + ('_mms' if mms else '')
    with open(out / f'{tag}_tbus.jsonl', 'w', encoding='utf-8') as fh:
        for x in recs: fh.write(json.dumps(x, ensure_ascii=False) + '\n')
    rng = random.Random(0)
    per = collections.defaultdict(list)
    for x in recs: per[x['label']].append(x['f0'])
    res = {'set': a.set, 'utterances': len(rows), 'tbus': len(recs), 'skips': dict(skip),
           'per_label': {(k or 'none'): {'n': len(v), 'mean_st': round(float(np.mean(v)), 3), 'sd': round(float(np.std(v)), 3)}
                         for k, v in sorted(per.items(), key=lambda kv: -len(kv[1]))},
           'at_thr': [metrics(recs, thr, rng) for thr in (0.0, 0.8, 0.95)]}
    if mms:   # E2b (tone/EVAL.md): unmarked counts as high
        res['aligner'] = 'MMS_FA 20 ms'; res['e2b_at_thr'] = [metrics(recs, thr, rng, high=HIGH_B) for thr in (0.0, 0.8, 0.95)]
    json.dump(res, open(out / f'{tag}_e2.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def teacher_hits(spot_dir, ids=None):
    """E2t tokens: slide-word hits at or above the decoy threshold with a Latin spelling of 5+ letters, one per
    (lesson, word, start time). Returns {lesson: [hit rows]}."""
    th = json.load(open(f'{spot_dir}/summary.json'))['threshold']; out = {}
    for fn in sorted(os.listdir(spot_dir)):
        i = fn[:-6]
        if not fn.endswith('.jsonl') or (ids and i not in ids): continue
        seen, hits = set(), []
        for l in open(f'{spot_dir}/{fn}', encoding='utf-8'):
            r = json.loads(l)
            if r['kind'] != 'slide' or r['score'] < th or len(r['latin']) < 5 or (r['word'], r['start_s']) in seen: continue
            seen.add((r['word'], r['start_s'])); hits.append(r)
        if hits: out[i] = hits
    return out


def teacher_lesson(job):
    """One lesson of E2t: decode the audio, F0 over the whole lesson once, then per hit: tone tier of Baba's written
    word, 20 ms keyword alignment in the hit span +-0.5 s, F0 normalised over the hit span +-3 s."""
    i, audio_dir, hits = job
    sys.path.insert(0, str(HERE / 'teacher')); from emit import read16
    model, d = mms_load()
    w = read16(f'{audio_dir}/{i}.mka'); dur = len(w) / MMS_SR
    t, f = f0_track(w, MMS_SR)
    half = hashlib.sha256(i.encode()).digest()[0] % 2
    skip = collections.Counter(); recs = []
    for h in hits:
        seg, labs = T.decompose(h['word']); la = h['latin']; tb = latin_tbus(la)
        if [v for v, _ in tb] != [u[0] for u in T.seg_units(seg) if u[0] in T.TBU] or len(tb) != len(labs):
            skip['tbu_mismatch'] += 1; continue
        ids = mms_ids(la, d)
        if ids is None: skip['unmappable'] += 1; continue
        a0 = max(0.0, h['start_s'] - 0.5); a1 = min(dur, h['end_s'] + 0.5)
        sp = kw_align(mms_logprobs(model, w[int(a0 * MMS_SR):int(a1 * MMS_SR)], MMS_SR), ids)
        if sp is None: skip['align_fail'] += 1; continue
        c = (t >= h['start_s'] - 3) & (t < h['end_s'] + 3)
        st = normalize_f0(t[c], f[c])
        if st is None: skip['unvoiced'] += 1; continue
        tc = t[c]; utt = f"{i}@{h['start_s']}"
        for ti, ((v, idx), lab) in enumerate(zip(tb, labs)):
            c0 = tb[ti - 1][1][-1] + 1 if ti else 0; c1 = idx[-1] + 1
            s0 = a0 + sp[c0][0] * MMS_FRAME
            s1 = a0 + (sp[c1][0] * MMS_FRAME if c1 < len(la) else (sp[-1][1] + 1) * MMS_FRAME + 0.08)
            s1 = min(max(s1, s0 + MMS_FRAME), s0 + 0.5)
            m = (tc >= s0) & (tc < s1) & ~np.isnan(st)
            if m.sum() < 2: skip['tbu_unvoiced'] += 1; continue
            recs.append({'utt': utt, 'lesson': i, 'half': half, 'word': h['word'], 'latin': la, 'ti': ti, 'tbu': v,
                         'label': lab, 'p': 1.0, 'f0': round(float(st[m].mean()), 3), 'start': round(s0, 3),
                         'end': round(s1, 3), 'voiced': int(m.sum())})
    return i, recs, skip


def cmd_teacher(a):
    """E2t in tone/EVAL.md: Baba's written marks against his own voice saying the slide words."""
    from multiprocessing import Pool
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    hits = teacher_hits(a.spot, set(a.ids) if a.ids else None)
    jobs = [(i, a.audio, hs) for i, hs in sorted(hits.items(), key=lambda kv: -len(kv[1]))]
    recs, skip = [], collections.Counter()
    with Pool(a.workers) as pool, open(out / 'teacher_tbus.jsonl', 'w', encoding='utf-8') as fh:
        for n, (i, rs, sk) in enumerate(pool.imap_unordered(teacher_lesson, jobs)):
            recs += rs; skip.update(sk)
            for x in rs: fh.write(json.dumps(x, ensure_ascii=False) + '\n')
            print(f'{n + 1}/{len(jobs)} {i}: {len(rs)} TBUs', flush=True)
    teacher_report(recs, {'lessons': len(hits), 'hits': sum(map(len, hits.values())), 'skips': dict(skip)}, out / 'teacher_e2t.json')


def cross_word_null(recs, high, rng, reps=20):
    """E2t2 control: every hit takes the label sequence of a random hit of a different written word with the same
    number of TBU records. If the marks did not describe these words' pitch, the true labels would do no better."""
    by = collections.defaultdict(list)
    for r in recs: by[r['utt']].append(r)
    pool = collections.defaultdict(list)
    for u, rs in by.items(): pool[len(rs)].append(u)
    aucs, accs = [], []
    for _ in range(reps):
        swapped = []
        for rs in by.values():
            for _ in range(50):
                v = rng.choice(pool[len(rs)])
                if by[v][0]['word'] != rs[0]['word']: break
            else: continue                                   # no other word has this many TBU records
            swapped += [dict(x, label=y['label']) for x, y in zip(rs, by[v])]
        m = metrics(swapped, 0.0, rng, reps=0, high=high, boot_key='lesson', shuffles=0)
        aucs.append(m['auc']); accs.append(m['contrast_acc'])
    return {'auc': round(float(np.mean(aucs)), 4), 'auc_sd': round(float(np.std(aucs)), 4),
            'contrast_acc': round(float(np.mean(accs)), 2)}


def teacher_report(recs, meta, path):
    """E2t and E2t2 numbers and verdicts from TBU records (tone/EVAL.md)."""
    rng = random.Random(0)
    per = collections.defaultdict(list)
    for x in recs: per[x['label']].append(x['f0'])
    halves = {}
    for h in (0, 1):
        rs = [r for r in recs if r['half'] == h]
        halves[h] = dict(metrics(rs, 0.0, rng, high=HIGH_B, boot_key='lesson'), cross_word_null=cross_word_null(rs, HIGH_B, rng))
    res = {'set': 'teacher', 'aligner': 'MMS_FA 20 ms', **meta,
           'hits_with_tbus': len({r['utt'] for r in recs}), 'tbus': len(recs),
           'per_label': {(k or 'none'): {'n': len(v), 'mean_st': round(float(np.mean(v)), 3), 'sd': round(float(np.std(v)), 3)}
                         for k, v in sorted(per.items(), key=lambda kv: -len(kv[1]))},
           'all': metrics(recs, 0.0, rng, high=HIGH_B, boot_key='lesson'),
           'marked_high_only': metrics(recs, 0.0, rng, high=HIGH, boot_key='lesson'),
           'half': halves}
    core = lambda m: m['auc'] is not None and m['auc'] >= 0.65 and (m['contrast_acc'] or 0) >= 60
    res['pass_e2t'] = all(core(m) and abs(m['shuffled_auc'] - 0.5) <= 0.03 for m in halves.values())
    res['pass_e2t2'] = all(core(m) and abs(m['cross_word_null']['auc'] - 0.5) <= 0.03 for m in halves.values())
    json.dump(res, open(path, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def cmd_teacher_stats(a):
    """Recompute the E2t/E2t2 report from a teacher_tbus.jsonl (no audio pass)."""
    recs = [json.loads(l) for l in open(a.tbus, encoding='utf-8')]
    teacher_report(recs, {'lessons': len({r['lesson'] for r in recs})}, a.tbus.replace('_tbus.jsonl', '_e2t.json'))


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
    x.add_argument('--limit', type=int, default=0); x.add_argument('--aligner', choices=('t1', 'mms'), default='t1')
    x = s.add_parser('teacher')
    for k in ('spot', 'audio', 'out'): x.add_argument('--' + k, required=True)
    x.add_argument('--workers', type=int, default=3); x.add_argument('--ids', nargs='*')
    x = s.add_parser('teacher-stats'); x.add_argument('--tbus', required=True)
    x = s.add_parser('check'); x.add_argument('--refs')
    x = s.add_parser('analyze'); x.add_argument('--tbus')
    a = p.parse_args(); {'run': cmd_run, 'teacher': cmd_teacher, 'teacher-stats': cmd_teacher_stats, 'check': cmd_check, 'analyze': cmd_analyze}[a.cmd](a)
