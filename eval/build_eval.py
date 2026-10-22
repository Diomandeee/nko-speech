#!/usr/bin/env python3
"""N'Ko references for the two held-out eval sets (R1-d in docs/PLAN.md), same ids as the encoder pilot.

  python3 build_eval.py --tune-index tune_index.jsonl --dev-refs dev_refs.jsonl --lexicon lexicon.json --out eval/

Writes tune_nko.jsonl / dev_nko.jsonl with {id, latin, nko_canonical, nko_rules[, nko_translit]} and stats.json:
  nko_canonical  labels/latin_to_nko.convert with the attested Wikipedia spellings (the reference every N'Ko CER uses)
  nko_rules      the same converter without the lexicon (shows how much the attested spellings move the reference)
  nko_translit   tune only: the letter-by-letter transliteration the pilot carried (bias measurement only, never scored)
All N'Ko is NFC and untoned (segment tier, tone/tone_tier.py).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'labels'))
import latin_to_nko as L2N


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(refs, hyps):
    return round(100 * sum(edit(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs)), 2)


def main():
    p = argparse.ArgumentParser()
    for k in ('tune-index', 'dev-refs', 'lexicon', 'out'): p.add_argument('--' + k)
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    att = L2N.load_attested(a.lexicon); stats = {'attested_keys': len(att)}
    for name, path in (('tune', a.tune_index), ('dev', a.dev_refs)):
        rows = [json.loads(l) for l in open(path, encoding='utf-8')]; outr = []
        for r in rows:
            o = {'id': r['id'], 'latin': r['latin'], 'nko_canonical': L2N.convert(r['latin'], att),
                 'nko_rules': L2N.convert(r['latin'])}
            if r.get('nko'): o['nko_translit'] = r['nko']
            outr.append(o)
        with open(out / f'{name}_nko.jsonl', 'w', encoding='utf-8') as fh:
            for o in outr: fh.write(json.dumps(o, ensure_ascii=False) + '\n')
        can = [o['nko_canonical'] for o in outr]
        s = {'rows': len(outr), 'chars': sum(map(len, can)),
             'cer_rules_vs_canonical': cer(can, [o['nko_rules'] for o in outr]),
             'rows_where_lexicon_changes_reference': sum(o['nko_rules'] != o['nko_canonical'] for o in outr)}
        tr = [o for o in outr if 'nko_translit' in o]
        if tr:
            s['translit_rows'] = len(tr)
            s['cer_translit_vs_canonical'] = cer([o['nko_canonical'] for o in tr], [o['nko_translit'] for o in tr])
        stats[name] = s
    json.dump(stats, open(out / 'stats.json', 'w'), indent=1); print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
