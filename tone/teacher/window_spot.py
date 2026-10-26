#!/usr/bin/env python3
"""Round 8 step 1 (PREREG-r8.md): find PARTS of slide lines Baba reads aloud. Every 5-word window (stride 2) of every
slide line of >= 4 words is searched with line_spot.run_lesson (same CTC keyword search, same decoy calibration);
the hits are later merged into phrases by build_r8.py. Window metadata (line text, first word index) is attached here.

  python3 window_spot.py --sets lessons_ocr_v2.jsonl:stage-r5/times134/frames-all:stage-r5/emis134/emissions \\
      up-v2/lessons_ocr_v2_new.jsonl:baba/frames-v2:stage-r5/emis398/emissions --out train-toned/r8/windows --workers 9
"""
import argparse, collections, glob, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import line_spot as LS

W, STRIDE, MIN_WORDS, POOL_MAX = 5, 2, 4, 300000
MARKS = set('߫߬߭߮߯߰߱߳')
SCRIPT = 'latin'


def nko_key(ws):
    """Round 9 (--script nko): one search key, the written words with tone marks removed, space-joined."""
    sys.path.insert(0, os.path.dirname(HERE)); import tone_tier as T
    return [tuple(''.join(c for c in T.written_norm(w) if c not in MARKS) for w in ws)]


def slide_windows(ocr_path):
    """frame -> {window text: words}, and frame -> {window text: (line text, first word index)}."""
    win, meta = collections.defaultdict(dict), collections.defaultdict(dict)
    for l in open(ocr_path, encoding='utf-8'):
        r = json.loads(l)
        if r['conf'] < LS.MIN_CONF: continue
        ws = [w for w in LS.NKO_WORD.findall(r['text']) if not re.search('[߀-߉]', w)]
        if len(ws) < MIN_WORDS: continue
        line = ' '.join(ws); starts = list(range(0, max(1, len(ws) - W + 1), STRIDE))
        if len(ws) > W and starts[-1] != len(ws) - W: starts.append(len(ws) - W)  # cover the line's end
        for s in starts:
            sub = ws[s:s + W]; t = ' '.join(sub)
            if t not in win[r['frame']]: win[r['frame']][t] = sub; meta[r['frame']][t] = (line, s)
    return win, meta


def main():
    p = argparse.ArgumentParser(); p.add_argument('--sets', nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=9); p.add_argument('--ids', nargs='*'); p.add_argument('--script', choices=['latin', 'nko'], default='latin')
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.script == 'nko': LS.line_latins = nko_key  # fork inherits the patched function in the workers
    jobs, allwin, allmeta = [], {}, {}
    for spec in a.sets:
        ocr, troot, edir = spec.split(':'); win, meta = slide_windows(ocr); allwin.update(win); allmeta.update(meta)
        for ep in sorted(glob.glob(f'{edir}/**/*.npz', recursive=True)):
            i = os.path.basename(ep)[:-4]
            if a.ids and i not in a.ids: continue
            tp = next(iter(glob.glob(f'{troot}/**/{glob.escape(i)}/times.json', recursive=True)), None)
            if tp: jobs.append((i, tp, ep, {k: v for k, v in win.items() if k.startswith(i + '/')}))
    pool = {}
    for ls in allwin.values():
        for t, ws in ls.items():
            if t not in pool:
                lats = LS.line_latins(ws)
                if lats: pool[t] = (t, len(ws), [' '.join(x) for x in lats])
    decoy_pool = list(pool.values()); random.Random(8).shuffle(decoy_pool); decoy_pool = decoy_pool[:POOL_MAX]
    nwin = sum(len(v) for v in allwin.values())
    print(f'{len(jobs)} lessons, {nwin} slide windows, decoy pool {len(decoy_pool)}', flush=True)
    jobs = [(i, tp, ep, ls, decoy_pool, n) for n, (i, tp, ep, ls) in enumerate(jobs)]
    from multiprocessing import Pool
    allrows = {}
    with Pool(a.workers) as pool_:
        for k, (i, rows) in enumerate(pool_.imap_unordered(LS.run_lesson, jobs)):
            for r in rows:
                if r['kind'] == 'slide':
                    line, s = allmeta.get(f'{i}/{r["frame"]}', {}).get(r['text'], (r['text'], 0)); r['line'] = line; r['w0'] = s
            with open(f'{a.out}/{i}.jsonl', 'w', encoding='utf-8') as f:
                for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
            allrows[i] = rows
            if (k + 1) % 20 == 0: print(f'{k + 1}/{len(jobs)} lessons', flush=True)
    dec = np.array([r['score'] for rs in allrows.values() for r in rs if r['kind'] == 'decoy'])
    sl = [r for rs in allrows.values() for r in rs if r['kind'] == 'slide']
    sweep = {}
    for dr in (0.005, 0.002, 0.001, 0.0007, 0.0005):
        t = float(np.quantile(dec, 1 - dr)); hr = sum(r['score'] >= t for r in sl) / max(1, len(sl))
        sweep[str(dr)] = {'threshold': round(t, 4), 'hit_rate': round(hr, 5), 'est_false_share': round(dr / hr, 4) if hr else None,
                          'hits': int(sum(r['score'] >= t for r in sl))}
    ok = [dr for dr in sweep if sweep[dr]['est_false_share'] is not None and sweep[dr]['est_false_share'] <= 0.05]
    chosen = max(ok, key=float) if ok else None  # the loosest decoy rate within 5% est. false (PREREG-r8)
    summary = {'lessons': len(allrows), 'slide_windows': len(sl), 'decoys': int(len(dec)), 'sweep': sweep, 'chosen_decoy_rate': chosen,
               'threshold': sweep[chosen]['threshold'] if chosen else None}
    json.dump(summary, open(f'{a.out}/summary.json', 'w'), indent=1); print('WINDOWS_DONE ' + json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
