#!/usr/bin/env python3
"""Round 8 step 1b (PREREG-r8.md): merge window hits into phrases, drop implausible rates, dedupe against round-5 whole
lines, cut 16 kHz flac clips (span +- 0.25 s), write index.jsonl in the round-5 phrase format (vowel spans filled later by
train_tone.py align-phrases).

  python3 build_r8.py --windows r8/windows --r5 r5/phrases/index.jsonl --audio ../baba/audio ../baba/audio-v2 --out r8/phrases
"""
import argparse, collections, glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import tone_tier as T
from build_r3 import CLS, NAMES, held_out
from build_r5 import cut

PAD, MIN_SPW, MAX_SPW = 0.25, 0.12, 1.2


def merge(hits):
    """hits of one (frame, line): [(w0, start, end, score)] -> merged [(w0, w1, start, end, best score)]."""
    out = []
    for w0, s, e, sc in sorted(hits, key=lambda h: (h[0], h[1])):
        w1 = w0 + 5
        if out and w0 < out[-1][1] and s >= out[-1][2] - 0.3:
            a = out[-1]; out[-1] = (a[0], max(a[1], w1), min(a[2], s), max(a[3], e), max(a[4], sc))
        else: out.append((w0, w1, s, e, sc))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--windows'); ap.add_argument('--r5'); ap.add_argument('--audio', nargs='+'); ap.add_argument('--out')
    ap.add_argument('--jobs', type=int, default=10); ap.add_argument('--round', default='p8'); a = ap.parse_args(); os.makedirs(f'{a.out}/clips', exist_ok=True)
    thr = json.load(open(f'{a.windows}/summary.json'))['threshold']
    r5 = collections.defaultdict(list)
    for l in open(a.r5, encoding='utf-8'):
        r = json.loads(l); r5[r['lesson']].append((r['lesson_s'] + PAD, r['lesson_s'] + r['dur'] - PAD))
    stats = collections.Counter(); index, jobs = [], []
    for f in sorted(glob.glob(f'{a.windows}/*.jsonl')):
        les = os.path.basename(f)[:-6]; by = collections.defaultdict(list)
        for l in open(f, encoding='utf-8'):
            r = json.loads(l)
            if r['kind'] == 'slide' and r['score'] >= thr: by[(r['frame'], r['line'])].append((r['w0'], r['start_s'], r['end_s'], r['score']))
        seen = []
        for (frame, line), hits in by.items():
            words = line.split()
            for w0, w1, s, e, sc in merge(hits):
                w1 = min(w1, len(words)); n = w1 - w0; spw = (e - s) / max(1, n)
                if not (MIN_SPW <= spw <= MAX_SPW): stats['rate_reject'] += 1; continue
                if any(min(e, b) - max(s, a_) > 0.5 * (e - s) for a_, b in r5.get(les, [])): stats['r5_overlap_kept_r5'] += 1; continue
                if any(min(e, b) - max(s, a_) > 0.5 * (e - s) for a_, b in seen): stats['dup_time'] += 1; continue
                seen.append((s, e))
                src = next((p for d in a.audio for p in glob.glob(f'{d}/{glob.escape(les)}.*')), None)
                if not src: stats['no_audio'] += 1; continue
                ws = [T.written_norm(w) for w in words[w0:w1]]; segs, cls, labs = [], [], []
                for w in ws:
                    seg, lb = T.decompose(w); segs.append(seg); labs += lb; cls += [CLS.get(x, -1) for x in lb]
                cs = max(0.0, s - PAD); d = e + PAD - cs; cid = f'{a.round}_{les}_{len(index):06d}'
                index.append({'id': cid, 'lesson': les, 'heldout': held_out(les), 'round': a.round, 'dur': round(d, 3), 'nko': ' '.join(ws), 'latin': '',
                              'seg': ' '.join(segs), 'tones': labs, 'cls': cls, 'marked': any(c in (1, 2) for c in cls), 'lesson_s': round(cs, 3),
                              'n_words': len(ws), 'score': round(sc, 4), 'vowels': None, 'src': a.round})
                jobs.append((src, f'{a.out}/clips/{cid}.flac', cs, d))
    with ThreadPoolExecutor(a.jobs) as ex: ok = list(ex.map(cut, jobs))
    index = [r for r, o in zip(index, ok) if o]; stats['cut_failed'] = ok.count(False)
    with open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as f:
        for r in index: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    nw = collections.Counter(min(r['n_words'], 12) for r in index)
    out = {**dict(stats), 'threshold': thr, 'phrases': len(index), 'hours': round(sum(r['dur'] for r in index) / 3600, 2),
           'train': sum(not r['heldout'] for r in index), 'heldout': sum(r['heldout'] for r in index),
           'train_hours': round(sum(r['dur'] for r in index if not r['heldout']) / 3600, 2), 'heldout_hours': round(sum(r['dur'] for r in index if r['heldout']) / 3600, 2),
           'lessons': len({r['lesson'] for r in index}), 'words': sum(r['n_words'] for r in index), 'n_words_hist': dict(sorted(nw.items())),
           'train_class_counts': {NAMES[k]: v for k, v in sorted(collections.Counter(c for r in index if not r['heldout'] for c in r['cls'] if c >= 0).items())}}
    json.dump(out, open(f'{a.out}/stats.json', 'w'), indent=1); print('BUILD8 ' + json.dumps(out))


if __name__ == '__main__':
    main()
