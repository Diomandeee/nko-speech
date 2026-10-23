#!/usr/bin/env python3
"""The N'Ko lexicon registry: one append-only, hash-chained word list (nip/NIP-0014.md).

A registry is a directory: chain.jsonl (one line per version) + vNNNN.jsonl (the records that version adds). Nothing
is ever edited; a change is a new version. Two record kinds:
  witness  a toned written form seen in a witness (NIP-0013): a written corpus, or the teacher's slides read by OCR.
           Fields: form, seg, tones, source, kind, count, refs (up to 3 locations).
  coin     a new word (NIP-0014): form (tagger-toned), seg, tones, tone_p, latin, gloss, derivation, origin, status,
           checks. status is candidate or rejected; a coin never becomes a witness by itself.
A chain line commits to its file (sha256), its parent line (sha256 of the parent's canonical JSON), the inputs it
read (path + sha256) and this file's own sha256, so `verify` can replay the chain.

  python3 registry.py add-words --reg <dir> --counts nqowiki_words.json --source nqowiki-20261022 --note ...
  python3 registry.py add-lines --reg <dir> --files nicolingua/*.nqo_Nkoo --source-prefix nicolingua --note ...
  python3 registry.py add-ocr   --reg <dir> --ocr lessons.jsonl --ckpt ocr.pt [--min-conf 0.9] --note ...
  python3 registry.py coin      --reg <dir> --candidates neologism_candidates.json --tagger tagger.pt --note ...
  python3 registry.py stats     --reg <dir> [--json out.json]
  python3 registry.py teacher-new --reg <dir> [--spot spot_dir] [--min-lessons 3] [--out view.jsonl]   (derived view)
  python3 registry.py verify    --reg <dir>
"""
import argparse, collections, datetime, hashlib, json, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'tone'), str(ROOT / 'labels')]
import tone_tier as T
import latin_to_nko as L

DIGIT = set('߀߁߂߃߄߅߆߇߈߉')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def canon(obj): return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha_obj(obj): return hashlib.sha256(canon(obj).encode()).hexdigest()


def chain(reg):
    p = Path(reg) / 'chain.jsonl'
    return [json.loads(l) for l in open(p, encoding='utf-8')] if p.exists() else []


def records(reg, upto=None):
    for c in chain(reg)[:upto]:
        for l in open(Path(reg) / c['file'], encoding='utf-8'): yield c['version'], json.loads(l)


def word_ok(w):
    """A lexicon word: N'Ko letters only (no digits), at least one TBU, and (segment, tones) composes back to exactly
    the written form (the ~0.1% that do not are typos such as doubled marks; tone/INVENTORY.md)."""
    if not w or set(w) & DIGIT: return False
    seg, tones = T.decompose(w)
    if T.tbu_count(seg) == 0: return False
    try: return T.compose(seg, tones) == T.written_norm(w)
    except ValueError: return False


def witness(form, source, kind, count, refs=()):
    seg, tones = T.decompose(form)
    return {'rec': 'witness', 'form': T.written_norm(form), 'seg': seg, 'tones': tones, 'source': source, 'kind': kind,
            'count': count, 'refs': list(refs)[:3]}


def commit(reg, recs, note, inputs, date):
    """Writes the next version. Records are sorted so the same inputs always give the same file and sha256."""
    reg = Path(reg); reg.mkdir(parents=True, exist_ok=True); ch = chain(reg)
    for r in recs:
        if unicodedata.normalize('NFC', r['form']) != r['form']: sys.exit(f'not NFC: {r["form"]!r}')
    recs = sorted(recs, key=lambda r: (r['rec'], r['form'], r.get('source', ''), canon(r)))
    v = len(ch) + 1; fn = f'v{v:04d}.jsonl'
    with open(reg / fn, 'w', encoding='utf-8') as f:
        for r in recs: f.write(canon(r) + '\n')
    line = {'version': v, 'file': fn, 'sha256': sha_file(reg / fn), 'records': len(recs),
            'parent': sha_obj(ch[-1]) if ch else None, 'note': note, 'date': date,
            'inputs': [{'path': Path(p).name, 'sha256': sha_file(p)} for p in inputs],
            'code_sha256': sha_file(__file__)}
    with open(reg / 'chain.jsonl', 'a', encoding='utf-8') as f: f.write(canon(line) + '\n')
    print(json.dumps({k: line[k] for k in ('version', 'file', 'records', 'sha256')}))


def attested(reg):
    """form -> {source: count}, and seg -> set of attested forms, over every witness record so far."""
    forms, segs = collections.defaultdict(collections.Counter), collections.defaultdict(set)
    for _, r in records(reg):
        if r['rec'] == 'witness': forms[r['form']][r['source']] += r['count']; segs[r['seg']].add(r['form'])
    return forms, segs


# ---- commands -----------------------------------------------------------------------------------------------------
def cmd_add_words(a):
    counts = json.load(open(a.counts, encoding='utf-8'))                  # {word: n} or [[word, n], ...]
    c = collections.Counter()
    for w, n in (counts.items() if isinstance(counts, dict) else counts):
        w = T.written_norm(w)
        if word_ok(w): c[w] += n
    commit(a.reg, [witness(w, a.source, 'written', n) for w, n in c.items()], a.note, [a.counts], a.date)


def cmd_add_lines(a):
    recs = []
    for p in a.files:
        c, _ = T.line_words(p); src = f'{a.source_prefix}:{Path(p).name.split(".")[0]}'
        merged = collections.Counter()
        for w, n in c.items():
            w = T.written_norm(w)
            if word_ok(w): merged[w] += n
        recs += [witness(w, src, 'written', n) for w, n in merged.items()]
    commit(a.reg, recs, a.note, a.files, a.date)


def cmd_add_ocr(a):
    """OCR lines from `tone/ocr/ocr.py frames` -> teacher witnesses, one source per lesson (the frame path's first
    directory is the lesson id). Only lines at or above --min-conf count (R1-OCR-REPORT: conf >= 0.9 reads ~91%
    lexicon-hit, < 0.6 is mostly Arabic, Latin or UI)."""
    ck = sha_file(a.ckpt)[:12]; c = collections.Counter(); refs = collections.defaultdict(list)
    kept = lines = 0
    for l in open(a.ocr, encoding='utf-8'):
        r = json.loads(l); lines += 1
        if r.get('conf', 0) < a.min_conf: continue
        kept += 1; lesson = Path(r['frame']).parts[0] if len(Path(r['frame']).parts) > 1 else Path(a.ocr).stem
        for w in r['text'].split():
            w = T.written_norm(''.join(ch for ch in w if T.NKO(ch)))
            if not word_ok(w): continue
            c[(w, lesson)] += 1
            if len(refs[(w, lesson)]) < 3: refs[(w, lesson)].append({'frame': r['frame'], 'box': r['box'], 'ckpt': ck})
    recs = [witness(w, f'{a.source_prefix}:{lesson}', 'teacher-ocr', n, refs[(w, lesson)]) for (w, lesson), n in c.items()]
    print(json.dumps({'lines': lines, 'kept_lines': kept, 'min_conf': a.min_conf}), file=sys.stderr)
    commit(a.reg, recs, a.note, [a.ocr, a.ckpt], a.date)


def cmd_coin(a):
    """Coined-word candidates -> coin records. The N'Ko is re-derived from the Latin with labels/latin_to_nko.py
    (the 2026-04 generator wrote o as ߋ, the af vowel swap), toned by the tagger, then checked:
      exact_collision     the toned form is already attested (it is an existing word, not a coinage) -> rejected
      tone_minimal_pairs  attested words with the same segment tier and different tones (allowed, flagged)
      roots_attested      every root's segment tier is attested somewhere."""
    sys.path.insert(0, str(ROOT / 'tone')); import tagger as TG
    forms, segs = attested(a.reg)
    if not forms: sys.exit('no witnesses yet: coinages are checked against attested words, add those first')
    data = json.load(open(a.candidates, encoding='utf-8'))
    cands = data['candidates'] if isinstance(data, dict) else data
    model, cid, lv = TG.load_tagger(a.tagger)
    items = []
    for c in cands:
        lat = c['word_latin'].lower(); seg = L.word_to_nko(lat)
        if not word_ok(seg): continue
        roots = [c['composition'][k] for k in ('root1', 'root2', 'root', 'suffix') if c.get('composition', {}).get(k)]
        items.append((c, lat, seg, roots))
    preds = TG.predict_seg(model, [s for _, _, s, _ in items], cid, lv, 'cpu')
    recs, seen = [], set()
    for (c, lat, seg, roots), out in zip(items, preds):
        tones = [l for l, _ in out]
        form = T.compose(seg, tones)
        if form in seen: continue
        seen.add(form)
        root_segs = [L.word_to_nko(r.lower().strip('-')) for r in roots]
        checks = {'exact_collision': form in forms,
                  'tone_minimal_pairs': sorted(segs.get(seg, set()) - {form}),
                  'roots_attested': all(rs in segs for rs in root_segs if rs)}
        recs.append({'rec': 'coin', 'form': form, 'seg': seg, 'tones': tones,
                     'tone_p': [round(max(p), 4) for _, p in out], 'latin': lat, 'gloss': c.get('gloss_english', ''),
                     'derivation': c.get('composition', {}), 'domain': c.get('domain', ''),
                     'origin': f'neologism-generator-{data.get("generator_version", "?")}' if isinstance(data, dict) else 'neologism',
                     'status': 'rejected' if checks['exact_collision'] or not checks['roots_attested'] else 'candidate',
                     'checks': checks})
    commit(a.reg, recs, a.note, [a.candidates, a.tagger], a.date)


def cmd_stats(a):
    forms, segs = attested(a.reg)
    by_kind = collections.Counter(); src_types = collections.defaultdict(set); teacher_only = 0; coins = collections.Counter()
    for _, r in records(a.reg):
        if r['rec'] == 'witness': by_kind[r['kind']] += r['count']; src_types[r['kind']].add(r['form'])
        else: coins[r['status']] += 1
    written = src_types['written']; teacher = src_types['teacher-ocr']
    out = {'versions': len(chain(a.reg)), 'attested_forms': len(forms), 'segments': len(segs),
           'tokens_by_kind': dict(by_kind), 'forms_by_kind': {k: len(v) for k, v in src_types.items()},
           'teacher_forms_not_in_written': len(teacher - written),
           'teacher_forms_in_written_pct': round(100 * len(teacher & written) / max(len(teacher), 1), 2),
           'segments_with_tone_variants': sum(1 for s in segs.values() if len(s) > 1),
           'coins': dict(coins)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json: json.dump(out, open(a.json, 'w'), ensure_ascii=False, indent=1)


def cmd_teacher_new(a):
    """Derived view, nothing committed: the teacher's forms that no written witness has, each with its evidence.
    lessons = how many lessons show it; spoken = times tone/teacher/spot.py heard Baba say it inside the window of a
    slide that shows it (score at or above that run's decoy threshold). Flags mark likely OCR artefacts: punct (an N'Ko
    punctuation or symbol sign inside the word) and double (the same letter twice in a row, which N'Ko spells with the
    length mark instead). tier: artefact if flagged, supported if spoken or in >= --min-lessons lessons, else single."""
    forms, segs = attested(a.reg)
    written = {f for f, src in forms.items() if any(not s.startswith('baba-ocr:') for s in src)}
    wsegs = {T.decompose(f)[0] for f in written}
    spoken = collections.Counter()
    if a.spot:
        th = json.load(open(Path(a.spot) / 'summary.json'))['threshold']
        for f in sorted(Path(a.spot).glob('*.jsonl')):
            seen = set()
            for l in open(f, encoding='utf-8'):
                r = json.loads(l)
                if r['kind'] != 'slide' or r['score'] < th: continue
                w = T.written_norm(''.join(ch for ch in r['word'] if T.NKO(ch)))
                if (w, r['start_s']) not in seen: seen.add((w, r['start_s'])); spoken[w] += 1
    rows = []
    for f, src in forms.items():
        if f in written: continue
        seg = T.decompose(f)[0]; base = [ch for ch in f if ch in T.TBU or ch in L.NKO_C]
        flags = [n for n, hit in (('punct', any('\u07f6' <= ch <= '\u07fa' for ch in f)),
                                  ('double', any(x == y for x, y in zip(base, base[1:])))) if hit]
        nl = len(src); sp = spoken[f]
        tier = 'artefact' if flags else 'supported' if sp or nl >= a.min_lessons else 'single'
        rows.append({'form': f, 'seg': seg, 'count': sum(src.values()), 'lessons': nl, 'spoken': sp, 'flags': flags,
                     'tone_variant_of_written': seg in wsegs, 'tier': tier})
    rows.sort(key=lambda r: (-r['spoken'], -r['lessons'], -r['count']))
    tiers = collections.Counter(r['tier'] for r in rows)
    out = {'teacher_only_forms': len(rows), 'tiers': dict(tiers), 'min_lessons': a.min_lessons,
           'supported_spoken': sum(r['tier'] == 'supported' and r['spoken'] > 0 for r in rows),
           'supported_tone_variants': sum(r['tier'] == 'supported' and r['tone_variant_of_written'] for r in rows),
           'spot': a.spot or None}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as fo:
            for r in rows: fo.write(json.dumps(r, ensure_ascii=False) + '\n')


def cmd_verify(a):
    """Replays the chain: file hashes, parent links, NFC, record rules. Exit 1 on the first broken link."""
    ch, prev, bad = chain(a.reg), None, []
    for c in ch:
        p = Path(a.reg) / c['file']
        if sha_file(p) != c['sha256']: bad.append(f'v{c["version"]}: file sha256 differs')
        if c['parent'] != (sha_obj(prev) if prev else None): bad.append(f'v{c["version"]}: parent link broken')
        n = 0
        for l in open(p, encoding='utf-8'):
            r = json.loads(l); n += 1
            if unicodedata.normalize('NFC', r['form']) != r['form']: bad.append(f'v{c["version"]}: not NFC {r["form"]!r}')
            if r['rec'] == 'witness' and T.compose(r['seg'], r['tones']) != r['form']:
                bad.append(f'v{c["version"]}: witness does not round-trip {r["form"]!r}')
            if r['rec'] == 'coin' and not (r.get('derivation') and r.get('tones') and r['status'] in ('candidate', 'rejected')):
                bad.append(f'v{c["version"]}: coin missing derivation/tones/status {r["form"]!r}')
        if n != c['records']: bad.append(f'v{c["version"]}: {n} records, chain says {c["records"]}')
        prev = c
    print(json.dumps({'versions': len(ch), 'ok': not bad, 'problems': bad[:20]}, ensure_ascii=False))
    sys.exit(1 if bad else 0)


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        reg = Path(d) / 'reg'; wc = Path(d) / 'w.json'
        json.dump({'ߡߐ߰': 5, 'ߞߊ߬ߙߊ߲': 2, '߁߂': 9}, open(wc, 'w'))
        cmd_add_words(argparse.Namespace(reg=reg, counts=wc, source='t', note='selftest', date='2026-10-22'))
        f, s = attested(reg); assert set(f) == {'ߡߐ߰', 'ߞߊ߬ߙߊ߲'}, f
        try: cmd_verify(argparse.Namespace(reg=reg))
        except SystemExit as e: assert e.code == 0
        (reg / 'v0001.jsonl').write_text((reg / 'v0001.jsonl').read_text().replace('"count":5', '"count":6'))
        try: cmd_verify(argparse.Namespace(reg=reg)); raise AssertionError('tamper not caught')
        except SystemExit as e: assert e.code == 1
    print('selftest ok')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    today = datetime.date.today().isoformat()
    def reg(x): x.add_argument('--reg', required=True); x.add_argument('--note', default=''); x.add_argument('--date', default=today); return x
    x = reg(s.add_parser('add-words')); x.add_argument('--counts', required=True); x.add_argument('--source', required=True)
    x = reg(s.add_parser('add-lines')); x.add_argument('--files', nargs='+', required=True); x.add_argument('--source-prefix', required=True)
    x = reg(s.add_parser('add-ocr')); x.add_argument('--ocr', required=True); x.add_argument('--ckpt', required=True)
    x.add_argument('--min-conf', type=float, default=0.9); x.add_argument('--source-prefix', default='baba-ocr')
    x = reg(s.add_parser('coin')); x.add_argument('--candidates', required=True); x.add_argument('--tagger', required=True)
    x = s.add_parser('stats'); x.add_argument('--reg', required=True); x.add_argument('--json')
    x = s.add_parser('teacher-new'); x.add_argument('--reg', required=True); x.add_argument('--spot')
    x.add_argument('--min-lessons', type=int, default=3); x.add_argument('--out')
    x = s.add_parser('verify'); x.add_argument('--reg', required=True)
    s.add_parser('selftest')
    a = p.parse_args()
    if a.cmd == 'selftest': selftest()
    else: {'add-words': cmd_add_words, 'add-lines': cmd_add_lines, 'add-ocr': cmd_add_ocr, 'coin': cmd_coin,
           'stats': cmd_stats, 'teacher-new': cmd_teacher_new, 'verify': cmd_verify}[a.cmd](a)
