#!/usr/bin/env python3
"""Teacher hits -> toned N'Ko clip set (rules in PREREG.md). Cuts 16 kHz mono flac clips with ffmpeg.

  python3 build_set.py --spot spot --audio baba/audio --round r1 --out train-toned/r1 [--jobs 10] [--pad 0.25] [--heldout-only 1]
"""
import argparse, collections, glob, hashlib, json, os, re, subprocess, sys, unicodedata
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tone_tier as T

LETTERS = re.compile(r'[a-zɛɔɲŋ]')


def held_out(lesson): return hashlib.sha256(lesson.encode()).digest()[0] % 10 == 0


def norm_latin(s):  # train_w2vbert.norm
    s = re.sub(r'\[[^\]]*\]', ' ', s).lower(); s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def lesson_rows(path, thr):
    rows = {}
    for l in open(path, encoding='utf-8'):
        r = json.loads(l)
        if r.get('kind') != 'slide' or r['score'] < thr: continue
        if len(LETTERS.findall(r['latin'].lower())) < 5: continue
        w = T.written_norm(r['word'])
        k = (w, round(r['start_s'], 2))
        if k not in rows or r['score'] > rows[k]['score']: rows[k] = {**r, 'word': w}
    # one word per stretch of audio: drop the lower-scored of two different words overlapping > half the shorter span
    keep = []
    for r in sorted(rows.values(), key=lambda r: -r['score']):
        ok = True
        for q in keep:
            ov = min(r['end_s'], q['end_s']) - max(r['start_s'], q['start_s'])
            if q['word'] != r['word'] and ov > 0.5 * min(r['end_s'] - r['start_s'], q['end_s'] - q['start_s']): ok = False; break
        if ok: keep.append(r)
    return sorted(keep, key=lambda r: r['start_s'])


def cut(job):
    src, out, s, d = job
    if os.path.exists(out) and os.path.getsize(out) > 0: return True
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-ss', f'{s:.3f}', '-t', f'{d:.3f}', '-i', src,
                        '-ac', '1', '-ar', '16000', '-c:a', 'flac', out], capture_output=True)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spot'); ap.add_argument('--audio'); ap.add_argument('--round'); ap.add_argument('--out')
    ap.add_argument('--jobs', type=int, default=10); ap.add_argument('--pad', type=float, default=0.25)
    ap.add_argument('--heldout-only', type=int, default=0); ap.add_argument('--threshold', type=float, default=None)
    a = ap.parse_args()
    thr = a.threshold if a.threshold is not None else json.load(open(f'{a.spot}/summary.json'))['threshold']
    os.makedirs(f'{a.out}/clips', exist_ok=True)
    index, jobs, stats = [], [], collections.Counter()
    for path in sorted(glob.glob(f'{a.spot}/*.jsonl')):
        lesson = os.path.basename(path)[:-6]
        src = next(iter(glob.glob(f'{a.audio}/{glob.escape(lesson)}.*')), None)
        if not src: stats['no_audio_lessons'] += 1; continue
        ho = held_out(lesson)
        if a.heldout_only and not ho: continue
        for i, r in enumerate(lesson_rows(path, thr)):
            s = max(0.0, r['start_s'] - a.pad); d = r['end_s'] + a.pad - s
            cid = f'{a.round}_{lesson}_{i:05d}'
            seg, labs = T.decompose(r['word'])
            index.append({'id': cid, 'lesson': lesson, 'heldout': ho, 'dur': round(d, 3), 'nko': r['word'],
                          'latin': norm_latin(r['latin']), 'seg': seg, 'tones': labs,
                          'marked': any(x not in ('', T.ELIDE) for x in labs), 'score': r['score'],
                          'start_s': r['start_s'], 'end_s': r['end_s'], 'round': a.round})
            jobs.append((src, f'{a.out}/clips/{cid}.flac', s, d))
            stats['heldout' if ho else 'train'] += 1
    with ThreadPoolExecutor(a.jobs) as ex: ok = list(ex.map(cut, jobs))
    index = [r for r, k in zip(index, ok) if k]; stats['cut_failed'] = ok.count(False)
    with open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as f:
        for r in index: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    stats['lessons_heldout'] = len({r['lesson'] for r in index if r['heldout']})
    stats['lessons_train'] = len({r['lesson'] for r in index if not r['heldout']})
    stats['hours'] = round(sum(r['dur'] for r in index) / 3600, 2); stats['threshold'] = thr
    json.dump(dict(stats), open(f'{a.out}/stats.json', 'w'), indent=1); print(json.dumps(dict(stats)))


if __name__ == '__main__':
    main()
