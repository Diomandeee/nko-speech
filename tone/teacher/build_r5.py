#!/usr/bin/env python3
"""Round 5 step 2 phrase set (PREREG-r5.md): line hits at or above --threshold -> 16 kHz flac clips cut at the CTC span
+- PAD from the lesson audio, index.jsonl with toned text, segment string, per-TBU classes and the lesson split.
Vowel spans are NOT set here (forced alignment on the GPU box fills them; see train_tone.py align-phrases).

  python3 build_r5.py --lines train-toned/r5/lines --threshold -0.464 --audio baba/audio baba/audio-v2 --out train-toned/r5/phrases --jobs 8
"""
import argparse, collections, glob, hashlib, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tone_tier as T
from build_r3 import CLS, NAMES, held_out  # same 4-class mapping and lesson split

PAD = 0.25


def cut(job):
    src, out, s, d = job
    if os.path.exists(out) and os.path.getsize(out) > 0: return True
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-ss', f'{s:.3f}', '-t', f'{d:.3f}', '-i', src, '-ac', '1', '-ar', '16000', '-c:a', 'flac', out], capture_output=True)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--lines'); ap.add_argument('--threshold', type=float); ap.add_argument('--audio', nargs='+')
    ap.add_argument('--out'); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
    os.makedirs(f'{a.out}/clips', exist_ok=True)
    uniq = {}
    for f in sorted(glob.glob(f'{a.lines}/*.jsonl')):
        i = os.path.basename(f)[:-6]
        if i == 'hits': continue
        for l in open(f, encoding='utf-8'):
            r = json.loads(l)
            if r['kind'] == 'slide' and r['score'] >= a.threshold: uniq.setdefault((i, r['text'], round(r['start_s'] * 2) / 2), (i, r))
    index, jobs, stats = [], [], collections.Counter()
    for k, (i, r) in enumerate(sorted(uniq.values(), key=lambda x: (x[0], x[1]['start_s']))):
        src = next((p for d in a.audio for p in glob.glob(f'{d}/{glob.escape(i)}.*')), None)
        if not src: stats['no_audio'] += 1; continue
        words = [T.written_norm(w) for w in r['text'].split()]
        segs, cls, labs_all = [], [], []
        for w in words:
            seg, labs = T.decompose(w); segs.append(seg); labs_all += labs; cls += [CLS.get(l, -1) for l in labs]
        s = max(0.0, r['start_s'] - PAD); d = r['end_s'] + PAD - s; cid = f'p5_{i}_{k:05d}'
        index.append({'id': cid, 'lesson': i, 'heldout': held_out(i), 'round': 'p5', 'dur': round(d, 3), 'nko': ' '.join(words), 'latin': r['latin'],
                      'seg': ' '.join(segs), 'tones': labs_all, 'cls': cls, 'marked': any(c in (1, 2) for c in cls), 'lesson_s': round(s, 3),
                      'n_words': len(words), 'score': r['score'], 'vowels': None})
        jobs.append((src, f'{a.out}/clips/{cid}.flac', s, d)); stats['heldout' if index[-1]['heldout'] else 'train'] += 1
    with ThreadPoolExecutor(a.jobs) as ex: ok = list(ex.map(cut, jobs))
    index = [r for r, o in zip(index, ok) if o]; stats['cut_failed'] = ok.count(False)
    with open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as f:
        for r in index: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    c = collections.Counter(x for r in index if not r['heldout'] for x in r['cls'] if x >= 0)
    out = {**dict(stats), 'phrases': len(index), 'hours': round(sum(r['dur'] for r in index) / 3600, 2), 'words': sum(r['n_words'] for r in index),
           'lessons_train': len({r['lesson'] for r in index if not r['heldout']}), 'lessons_heldout': len({r['lesson'] for r in index if r['heldout']}),
           'train_class_counts': {NAMES[k]: v for k, v in sorted(c.items())}, 'threshold': a.threshold}
    json.dump(out, open(f'{a.out}/stats.json', 'w'), indent=1); print(json.dumps(out))


if __name__ == '__main__':
    main()
