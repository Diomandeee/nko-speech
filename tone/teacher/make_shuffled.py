#!/usr/bin/env python3
"""Phase 6b control G: copy a pseudo-phrase set with each item's tone classes shuffled among its own vowels (same counts,
wrong positions); clips shared by symlink. Usage: make_shuffled.py pseudo pseudo_shuf"""
import json, os, random, sys
src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
if not os.path.exists(f'{dst}/clips'): os.symlink(os.path.abspath(f'{src}/clips'), f'{dst}/clips')
rng = random.Random(6); n = 0
with open(f'{dst}/index.jsonl', 'w', encoding='utf-8') as f:
    for l in open(f'{src}/index.jsonl', encoding='utf-8'):
        r = json.loads(l); cls = list(r['cls']); pos = [i for i, c in enumerate(cls) if c >= 0]; vals = [cls[i] for i in pos]; rng.shuffle(vals)
        for i, v in zip(pos, vals): cls[i] = v
        r['cls'] = cls; r['round'] = 'p6'; r['id'] = r['id'].replace('p6_', 'p6s_', 1) if False else r['id']; f.write(json.dumps(r, ensure_ascii=False) + '\n'); n += 1
print('shuffled', n)
