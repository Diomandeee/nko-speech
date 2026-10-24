#!/usr/bin/env python3
"""Round 5 step 1 (PREREG-r5.md): find whole slide lines Baba reads aloud. Same search and decoy calibration as
tone/teacher/spot.py, applied to lines of >= 3 words instead of single words.

  python3 line_spot.py --sets lessons_ocr_v2.jsonl:stage-r5/times134:stage-r5/emis134 up-v2/lessons_ocr_v2_new.jsonl:baba/frames-v2:stage-r5/emis398 --out train-toned/r5/lines --workers 8
Output: <out>/<id>.jsonl (kind slide|decoy, frame, text, latin, n_words, score, start_s, end_s, slide_s), <out>/summary.json
"""
import argparse, collections, glob, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'labels'))
from spot import keyword_scores, NKO_WORD  # noqa: E402
from latin_to_nko import nko_to_latin  # noqa: E402

MIN_CONF, PAD, MIN_WORDS, DECOY_RATE, VARIANTS = 0.9, 5.0, 3, 0.02, 3


def line_latins(words):
    """Up to VARIANTS Latin readings of a line: the k-th spelling of every word (k = 1..3 where it exists)."""
    per = [nko_to_latin(w) for w in words]
    if any(not p for p in per): return None
    out = []
    for k in range(VARIANTS):
        out.append([p[min(k, len(p) - 1)] for p in per])
    return list(dict.fromkeys(tuple(x) for x in out))


def slide_lines(ocr_path):
    """frame -> {line text: [words]} for lines of >= MIN_WORDS convertible words."""
    by = collections.defaultdict(dict)
    for l in open(ocr_path, encoding='utf-8'):
        r = json.loads(l)
        if r['conf'] < MIN_CONF: continue
        ws = [w for w in NKO_WORD.findall(r['text']) if not re.search('[߀-߉]', w)]
        if len(ws) < MIN_WORDS: continue
        text = ' '.join(ws)
        if text not in by[r['frame']]: by[r['frame']][text] = ws
    return by


def run_lesson(args):
    i, times_path, emis_path, lines, decoy_pool, seed = args
    times = json.load(open(times_path)); d = np.load(emis_path); lp = d['lp'].astype(np.float32); fs = float(d['frame_s'])
    cid = {c: j + 1 for j, c in enumerate(d['vocab'])}; sep = ' ' if ' ' in cid else ''
    e = lp - lp.max(1, keepdims=True)
    fr = sorted(times['frames'].items(), key=lambda x: x[1]); end_s = times['audio']['duration_s']
    rng = random.Random(seed); rows = []
    for n, (f, t0) in enumerate(fr):
        t1 = fr[n + 1][1] if n + 1 < len(fr) else end_s
        ls = lines.get(f'{i}/{f}', {})
        items = []
        for text, ws in sorted(ls.items()):
            lats = line_latins(ws)
            if not lats: continue
            lats = [sep.join(x) for x in lats if all(c in cid for c in sep.join(x))]
            if lats: items.append(('slide', text, len(ws), lats))
        if not items: continue
        for _, text, nw, lats in list(items):
            L = len(lats[0])
            for _ in range(40):
                dt, dnw, dlats = rng.choice(decoy_pool)
                if dt not in ls and abs(len(dlats[0]) - L) <= max(3, 0.15 * L): items.append(('decoy', dt, dnw, dlats)); break
        a0, a1 = int(max(0, t0 - PAD) / fs), int(min(end_s, t1 + PAD) / fs)
        if a1 - a0 < 25: continue
        kws, owner = [], []
        for j, (_, text, nw, lats) in enumerate(items):
            for x in lats:
                k = [cid[c] for c in x if c in cid]
                if k and len(k) * 1.0 <= a1 - a0: kws.append(k); owner.append((j, x))
        if not kws: continue
        sc, s0, s1 = keyword_scores(e[a0:a1], kws)
        best = {}
        for (j, x), s, b, en in zip(owner, sc, s0, s1):
            if j not in best or s > best[j][0]: best[j] = (float(s), x, int(b), int(en))
        for j, (kind, text, nw, _) in enumerate(items):
            if j not in best: continue
            s, x, b, en = best[j]
            rows.append({'kind': kind, 'frame': f, 'text': text, 'latin': x, 'n_words': nw, 'score': round(s, 4),
                         'start_s': round((a0 + b) * fs, 2), 'end_s': round((a0 + en + 1) * fs, 2), 'slide_s': [round(t0, 2), round(t1, 2)]})
    return i, rows


def main():
    p = argparse.ArgumentParser(); p.add_argument('--sets', nargs='+', help='ocr.jsonl:times_root:emissions_dir')
    p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=8); p.add_argument('--ids', nargs='*')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs, all_lines = [], {}
    for spec in a.sets:
        ocr, troot, edir = spec.split(':'); lines = slide_lines(ocr); all_lines.update(lines)
        for ep in sorted(glob.glob(f'{edir}/**/*.npz', recursive=True)):
            i = os.path.basename(ep)[:-4]
            if a.ids and i not in a.ids: continue
            tp = next(iter(glob.glob(f'{troot}/**/{glob.escape(i)}/times.json', recursive=True)), None)
            if not tp: continue
            jobs.append((i, tp, ep, {k: v for k, v in lines.items() if k.startswith(i + '/')}))
    pool = {}
    for fr, ls in all_lines.items():
        for text, ws in ls.items():
            if text not in pool:
                lats = line_latins(ws)
                if lats: pool[text] = (text, len(ws), [' '.join(x) for x in lats])
    decoy_pool = list(pool.values()); print(f'{len(jobs)} lessons, {len(decoy_pool)} distinct lines in the decoy pool', flush=True)
    jobs = [(i, tp, ep, ls, decoy_pool, n) for n, (i, tp, ep, ls) in enumerate(jobs)]
    from multiprocessing import Pool
    allrows = {}
    with Pool(a.workers) as pool_:
        for k, (i, rows) in enumerate(pool_.imap_unordered(run_lesson, jobs)):
            with open(f'{a.out}/{i}.jsonl', 'w', encoding='utf-8') as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
            allrows[i] = rows
            if (k + 1) % 20 == 0: print(f'{k + 1}/{len(jobs)} lessons', flush=True)
    dec = np.array([r['score'] for rs in allrows.values() for r in rs if r['kind'] == 'decoy'])
    sl = [r for rs in allrows.values() for r in rs if r['kind'] == 'slide']
    th = float(np.quantile(dec, 1 - DECOY_RATE)) if len(dec) else None
    hits = [r for r in sl if r['score'] >= th]
    uniq = {}
    for i, rs in allrows.items():
        for r in rs:
            if r['kind'] == 'slide' and r['score'] >= th: uniq.setdefault((i, r['text'], round(r['start_s'] * 2) / 2), r)
    hit_rate = len(hits) / max(1, len(sl)); hours = sum(r['end_s'] - r['start_s'] for r in uniq.values()) / 3600
    bucket = lambda n: '3' if n == 3 else '4-5' if n <= 5 else '6-8' if n <= 8 else '9+'
    byw = collections.defaultdict(lambda: [0, 0, 0])
    for rs in allrows.values():
        for r in rs:
            b = byw[bucket(r['n_words'])]
            if r['kind'] == 'slide': b[0] += 1; b[1] += r['score'] >= th
            else: b[2] += r['score'] >= th
    sweep = {}  # stricter thresholds: decoy rate -> threshold, hit rate, est. false share, unique hits, hours
    for dr in (0.02, 0.01, 0.005, 0.002):
        t = float(np.quantile(dec, 1 - dr)); u = {}
        for i, rs in allrows.items():
            for r in rs:
                if r['kind'] == 'slide' and r['score'] >= t: u.setdefault((i, r['text'], round(r['start_s'] * 2) / 2), r)
        hr = sum(r['score'] >= t for r in sl) / max(1, len(sl))
        sweep[str(dr)] = {'threshold': round(t, 4), 'line_hit_rate': round(hr, 4), 'est_false_hit_share': round(dr / hr, 4) if hr else None,
                          'unique_hits': len(u), 'hit_hours': round(sum(r['end_s'] - r['start_s'] for r in u.values()) / 3600, 2),
                          'lessons_with_hits': len({k[0] for k in u})}
    summary = {'lessons': len(allrows), 'lessons_with_hits': len({k[0] for k in uniq}), 'slide_lines': len(sl), 'decoys': int(len(dec)), 'threshold_sweep': sweep,
               'decoy_rate': DECOY_RATE, 'threshold': th, 'line_hit_rate': hit_rate, 'est_false_hit_share': round(DECOY_RATE / hit_rate, 4) if hit_rate else None,
               'unique_hits': len(uniq), 'hit_hours': round(hours, 2), 'hit_words': sum(r['n_words'] for r in uniq.values()),
               'by_words': {k: dict(zip(('slide', 'slide_hits', 'decoy_hits'), v)) for k, v in sorted(byw.items())},
               'slide_score_quantiles': {q: float(np.quantile([r['score'] for r in sl], q)) for q in (0.1, 0.5, 0.9)} if sl else {},
               'decoy_score_quantiles': {q: float(np.quantile(dec, q)) for q in (0.1, 0.5, 0.9)} if len(dec) else {}}
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1)
    with open(f'{a.out}/hits.jsonl', 'w', encoding='utf-8') as f:
        for (i, _, _), r in sorted(uniq.items()): f.write(json.dumps({'lesson': i, **r}, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
