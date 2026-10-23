#!/usr/bin/env python3
"""Teacher line, step 3: find where Baba says the words on his slide (docs/PROGRAM.md line 1, NIP-0013).

For each de-duplicated frame of a lesson (tone/ocr/lesson_frames.sh --times), the slide is on screen from its time
until the next frame's time. The window is that span widened by PAD seconds on each side (frames are sampled every
10 s, so a change is only known to within 10 s). Every word on the slide (OCR lines at conf >= MIN_CONF) is turned
into its Latin spellings (labels/latin_to_nko.nko_to_latin) and searched for in T1's CTC log-probs over the window
(tone/teacher/emit.py) with a keyword Viterbi: free start and end, emissions normalised by the frame's best class,
so a perfect match scores 0 and the score is the mean log-prob shortfall per character.

Calibration without labels: each window is also searched for DECOYS, words from other lessons' slides that are not
on this slide, matched on Latin length. The threshold is the score that DECOY_RATE of decoys reach; a slide word at or
above it is a hit. Decoys and slide words go through the same search, so the excess of slide-word hits over the
decoy rate is the evidence that Baba says what is on screen, and the decoy rate bounds the false hits.

  spot.py --frames baba/frames-all --ocr lessons_ocr_v2.jsonl --emissions emissions --out spot [--workers 8]
Output: <out>/<id>.jsonl (one row per searched word: kind slide|decoy, frame, word, latin, start_s, end_s, score;
        start/end are the CTC spike span, shorter than the spoken word)
        <out>/summary.json (threshold, hit rates, per-lesson counts)
"""
import argparse, collections, json, os, random, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'labels'))
from latin_to_nko import nko_to_latin  # noqa: E402

MIN_CONF, PAD, MIN_LATIN, DECOY_RATE = 0.9, 5.0, 4, 0.02
NKO_WORD = re.compile(r'[ߊ-ߵ]+')


def slide_words(ocr_path, min_conf):
    by = collections.defaultdict(set)
    for l in open(ocr_path, encoding='utf-8'):
        r = json.loads(l)
        if r['conf'] < min_conf: continue
        for w in NKO_WORD.findall(r['text']):
            if re.search('[߀-߉]', w): continue
            by[r['frame']].add(w)
    return by


def keyword_scores(e, kws):
    """e: [T, V+1] normalised log-probs (<= 0, blank 0). kws: list of index lists. Returns per keyword
    (score per char, start frame, end frame) of the best free-start, free-end CTC path."""
    T = len(e); K = len(kws); L = max(len(k) for k in kws); S = 2 * L + 1
    lab = np.zeros((K, S), np.int64); valid = np.zeros((K, S), bool); skip = np.zeros((K, S), bool); last = np.zeros(K, np.int64)
    for i, k in enumerate(kws):
        n = 2 * len(k) + 1; lab[i, 1:n:2] = k; valid[i, :n] = True; last[i] = n - 2
        for s in range(3, n, 2): skip[i, s] = k[(s - 1) // 2] != k[(s - 3) // 2]
    NEG = -1e9
    a = np.full((K, S), NEG); st = np.zeros((K, S), np.int64)
    best = np.full(K, NEG); bs = np.zeros(K, np.int64); be = np.zeros(K, np.int64)
    rows = np.arange(K)
    for t in range(T):
        em = e[t][lab]
        p0 = a; p1 = np.concatenate([np.full((K, 1), NEG), a[:, :-1]], 1); p2 = np.concatenate([np.full((K, 2), NEG), a[:, :-2]], 1)
        s0 = st; s1 = np.concatenate([np.zeros((K, 1), np.int64), st[:, :-1]], 1); s2 = np.concatenate([np.zeros((K, 2), np.int64), st[:, :-2]], 1)
        p2 = np.where(skip, p2, NEG)
        m = np.maximum(np.maximum(p0, p1), p2)
        src = np.where(m == p0, s0, np.where(m == p1, s1, s2))
        fresh = (m < 0.0) & (np.arange(S) == 1)[None, :]          # starting the word here beats any path into state 1
        m = np.where(fresh, 0.0, m); src = np.where(fresh, t, src)
        a = np.where(valid, m + em, NEG); st = src
        end = a[rows, last]; better = end > best
        best = np.where(better, end, best); bs = np.where(better, st[rows, last], bs); be = np.where(better, t, be)
    n = np.array([len(k) for k in kws])
    return best / n, bs, be


def run_lesson(args):
    i, frames_dir, emis_dir, words, decoy_pool, seed = args
    times = json.load(open(f'{frames_dir}/{i}/times.json'))
    d = np.load(f'{emis_dir}/{i}.npz'); lp = d['lp'].astype(np.float32); fs = float(d['frame_s'])
    cid = {c: j + 1 for j, c in enumerate(d['vocab'])}
    e = lp - lp.max(1, keepdims=True)
    fr = sorted(times['frames'].items(), key=lambda x: x[1]); end_s = times['audio']['duration_s']
    rng = random.Random(seed); rows = []
    for n, (f, t0) in enumerate(fr):
        t1 = fr[n + 1][1] if n + 1 < len(fr) else end_s
        ws = words.get(f'{i}/{f}', set())
        items = []
        for w in sorted(ws):
            lat = [x for x in nko_to_latin(w) if len(x) >= MIN_LATIN and all(c in cid for c in x)]
            if lat: items.append(('slide', w, lat))
        if not items: continue
        for _, w, lat in list(items):
            for _ in range(20):
                dw, dlat = rng.choice(decoy_pool)
                if dw not in ws and abs(len(dlat[0]) - len(lat[0])) <= 1: items.append(('decoy', dw, dlat)); break
        a0, a1 = int(max(0, t0 - PAD) / fs), int(min(end_s, t1 + PAD) / fs)
        if a1 - a0 < 5: continue
        kws, owner = [], []
        for j, (_, w, lat) in enumerate(items):
            for x in lat: kws.append([cid[c] for c in x]); owner.append((j, x))
        sc, s0, s1 = keyword_scores(e[a0:a1], kws)
        best = {}
        for (j, x), s, b, en in zip(owner, sc, s0, s1):
            if j not in best or s > best[j][0]: best[j] = (float(s), x, int(b), int(en))
        for j, (kind, w, _) in enumerate(items):
            s, x, b, en = best[j]
            rows.append({'kind': kind, 'frame': f, 'word': w, 'latin': x, 'score': round(s, 4),
                         'start_s': round((a0 + b) * fs, 2), 'end_s': round((a0 + en + 1) * fs, 2),
                         'slide_s': [round(t0, 2), round(t1, 2)]})
    return i, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frames', required=True); p.add_argument('--ocr', required=True); p.add_argument('--emissions', required=True)
    p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=4); p.add_argument('--ids', nargs='*')
    a = p.parse_args()
    words = slide_words(a.ocr, MIN_CONF)
    pool = sorted({w for ws in words.values() for w in ws})
    decoy_pool = [(w, l) for w in pool for l in [[x for x in nko_to_latin(w) if len(x) >= MIN_LATIN]] if l]
    ids = a.ids or sorted(f[:-4] for f in os.listdir(a.emissions) if f.endswith('.npz') and not f.endswith('.part.npz'))
    ids = [i for i in ids if os.path.exists(f'{a.frames}/{i}/times.json')]
    os.makedirs(a.out, exist_ok=True)
    from multiprocessing import Pool
    jobs = [(i, a.frames, a.emissions, {k: v for k, v in words.items() if k.startswith(i + '/')}, decoy_pool, n)
            for n, i in enumerate(ids)]
    allrows = {}
    with Pool(a.workers) as pool_:
        for i, rows in pool_.imap_unordered(run_lesson, jobs):
            with open(f'{a.out}/{i}.jsonl', 'w', encoding='utf-8') as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
            allrows[i] = rows; print(i, len(rows), 'rows', flush=True)
    dec = np.array([r['score'] for rs in allrows.values() for r in rs if r['kind'] == 'decoy'])
    sl = np.array([r['score'] for rs in allrows.values() for r in rs if r['kind'] == 'slide'])
    th = float(np.quantile(dec, 1 - DECOY_RATE)) if len(dec) else None
    per = {i: {'slide': sum(r['kind'] == 'slide' for r in rs), 'hits': sum(r['kind'] == 'slide' and r['score'] >= th for r in rs)}
           for i, rs in allrows.items()}
    hit_rate = float((sl >= th).mean()) if len(sl) else None
    uniq = {(i, r['word'], r['start_s']) for i, rs in allrows.items() for r in rs if r['kind'] == 'slide' and r['score'] >= th}
    by_len = collections.defaultdict(lambda: [0, 0, 0])   # latin length -> slide words, slide hits, decoy hits
    for rs in allrows.values():
        for r in rs:
            b = by_len[min(len(r['latin']), 9)]
            if r['kind'] == 'slide': b[0] += 1; b[1] += r['score'] >= th
            else: b[2] += r['score'] >= th
    summary = {'lessons': len(allrows), 'slide_words': int(len(sl)), 'decoys': int(len(dec)), 'decoy_rate': DECOY_RATE,
               'threshold': th, 'slide_hit_rate': hit_rate,
               'est_false_hit_share': round(DECOY_RATE / hit_rate, 4) if hit_rate else None,
               'unique_hits': len(uniq),   # the same word found at the same time from two overlapping windows counts once
               'by_latin_length': {k: dict(zip(('slide', 'slide_hits', 'decoy_hits'), v)) for k, v in sorted(by_len.items())},
               'slide_score_quantiles': {q: float(np.quantile(sl, q)) for q in (0.1, 0.5, 0.9)} if len(sl) else {},
               'decoy_score_quantiles': {q: float(np.quantile(dec, q)) for q in (0.1, 0.5, 0.9)} if len(dec) else {},
               'per_lesson': per}
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_lesson'}, indent=1))


if __name__ == '__main__':
    main()
