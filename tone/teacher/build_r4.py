#!/usr/bin/env python3
"""Round-4 set (PREREG-r4.md): as round 3, but a word whose E2t pass skipped a vowel (unvoiced) or carries a rare mark is
kept, that vowel gets class -1 (no span) and is ignored by the tone loss and metrics.
Round-3 set from the E2t/E2t2 aligned vowels (PREREG-r3.md): per hit a tight 16 kHz flac clip, vowel spans
relative to the clip, 4-class tone labels, and an F0 track (10 ms, semitones re the word +-1.5 s window median,
declination removed) stored as .npy. Lesson audio is decoded once per lesson.

  python3 build_r4.py --tbus e2t/teacher_tbus.jsonl:baba/audio e2t2/teacher_tbus.jsonl:baba/audio-v2 --out train-toned/r4 --jobs 8
"""
import argparse, collections, hashlib, json, os, subprocess, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tone_tier as T
import pitch_evidence as PE

SR = 16000; EDGE = 0.08; PAD = 0.05; WIN = 1.5
CLS = {'': 0, '߫': 1, '߯': 1, '߮': 1, '߬': 2, '߰': 2, '-': 3}  # none, high, low, elided; anything else -> drop
NAMES = ['none', 'high', 'low', 'elided']


def held_out(lesson): return hashlib.sha256(lesson.encode()).digest()[0] % 10 == 0


def decode(path):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32767


def lesson_job(args):
    lesson, audio_dir, rows, out, rnd = args
    import soundfile as sf
    src = f'{audio_dir}/{lesson}.mka'
    if not os.path.exists(src): return lesson, [], {'no_audio': 1}
    w = decode(src); dur = len(w) / SR; ho = held_out(lesson); skip = collections.Counter(); recs = []
    by = collections.defaultdict(list)
    for r in rows: by[r['utt']].append(r)
    for k, (utt, vs) in enumerate(sorted(by.items(), key=lambda kv: kv[1][0]['start'])):
        word = T.written_norm(vs[0]['word']); seg, labs = T.decompose(word); byti = {r['ti']: r for r in vs}
        if any(ti >= len(labs) for ti in byti) or not byti: skip['tbu_index'] += 1; continue
        pres = [byti.get(i) for i in range(len(labs))]  # None = vowel skipped by the E2t pass (unvoiced)
        if sum(p is None for p in pres): skip['words_with_missing_vowel'] += 1
        if any(l not in CLS for l in labs): skip['words_with_rare_mark'] += 1
        first = next(p for p in pres if p); last = next(p for p in reversed(pres) if p)
        s0 = max(0.0, first['start'] - EDGE - PAD - (0.15 if pres[0] is None else 0.0))
        s1 = min(dur, last['end'] + EDGE + PAD + (0.15 if pres[-1] is None else 0.0))
        if s1 - s0 < 0.1: skip['tiny'] += 1; continue
        clip = w[int(s0 * SR):int(s1 * SR)]
        a0, a1 = max(0.0, s0 - WIN), min(dur, s1 + WIN)
        t, f = PE.f0_track(w[int(a0 * SR):int(a1 * SR)], SR); st = PE.normalize_f0(t, f)
        if st is None: skip['unvoiced_window'] += 1; continue
        # resample the window track onto a 10 ms grid starting at the clip start
        grid = np.arange(0, s1 - s0, 0.01); tw = t + a0 - s0
        ok = ~np.isnan(st); f0 = np.full(len(grid), np.nan, np.float32)
        if ok.sum() >= 2:
            idx = np.searchsorted(tw[ok], grid); idx = np.clip(idx, 0, ok.sum() - 1)
            near = np.abs(tw[ok][idx] - grid) <= 0.006; f0[near] = st[ok][idx][near]
        cid = f'{rnd}_{lesson}_{k:05d}'
        sf.write(f'{out}/clips/{cid}.flac', clip, SR); np.save(f'{out}/f0/{cid}.npy', f0)
        cls = [CLS.get(l, -1) if p else -1 for l, p in zip(labs, pres)]
        recs.append({'id': cid, 'lesson': lesson, 'heldout': ho, 'round': rnd, 'utt': utt, 'dur': round(s1 - s0, 3),
                     'nko': word, 'latin': vs[0]['latin'], 'seg': seg, 'tones': labs, 'cls': cls,
                     'marked': any(l not in ('', '-') for l in labs), 'lesson_s': round(s0, 3),
                     'missing_vowels': sum(c < 0 for c in cls),
                     'vowels': [({'start': round(p['start'] - s0, 3), 'end': round(p['end'] - s0, 3), 'tbu': p['tbu'],
                                  'f0_mean': p['f0']} if p else {'start': None, 'end': None, 'tbu': None, 'f0_mean': None}) for p in pres]})
    return lesson, recs, skip


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tbus', nargs='+'); ap.add_argument('--out'); ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args(); os.makedirs(f'{a.out}/clips', exist_ok=True); os.makedirs(f'{a.out}/f0', exist_ok=True)
    jobs = []
    for i, spec in enumerate(a.tbus):
        path, audio = spec.split(':'); by = collections.defaultdict(list)
        for l in open(path, encoding='utf-8'):
            r = json.loads(l); by[r['lesson']].append(r)
        jobs += [(les, audio, rows, a.out, f'r{i + 1}') for les, rows in by.items()]
    index, skips, done = [], collections.Counter(), 0
    with ProcessPoolExecutor(a.jobs) as ex, open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as f:
        for les, recs, sk in ex.map(lesson_job, jobs):
            skips.update(sk); index += recs; done += 1
            for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
            if done % 25 == 0: print(f'{done}/{len(jobs)} lessons, {len(index)} hits', flush=True)
    cls = collections.Counter(c for r in index if not r['heldout'] for c in r['cls'] if c >= 0)
    ign = sum(c < 0 for r in index if not r['heldout'] for c in r['cls'])
    st = {'hits': len(index), 'train': sum(not r['heldout'] for r in index), 'heldout': sum(r['heldout'] for r in index),
          'lessons_train': len({r['lesson'] for r in index if not r['heldout']}), 'lessons_heldout': len({r['lesson'] for r in index if r['heldout']}),
          'hours': round(sum(r['dur'] for r in index) / 3600, 2), 'train_class_counts': {NAMES[k]: v for k, v in sorted(cls.items())}, 'train_vowels_ignored': ign,
          'hits_with_missing_vowel': sum(r['missing_vowels'] > 0 for r in index),
          'skips': dict(skips)}
    json.dump(st, open(f'{a.out}/stats.json', 'w'), indent=1); print(json.dumps(st))


if __name__ == '__main__':
    main()
