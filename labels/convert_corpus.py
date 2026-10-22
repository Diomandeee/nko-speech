#!/usr/bin/env python3
"""Every Latin label source the T1 recipe trains on -> canonical untoned N'Ko (segment tier), one jsonl.

Sources (same text as the pilot's lm_plus2 / T1 training; revisions pinned as in encoder-pilot/train_w2vbert.py):
  pairs   corrected_pairs_290k_nko_standard.jsonl (afvoices human-corrected + bam-asr-early), minus validation ids
  kunkado RobotsMali/kunkado @be43c51b human-reviewed/train-*, column corrected-label (CC-BY-SA-4.0)
  jeli    RobotsMali/jeli-asr @e0afc028 jeli-asr-rmai/train/data-*, column bam (CC-BY-4.0)
  semi    T1's agreement-filtered kunkado semi labels (semi_0/1.jsonl, 29,204 clips)
Only label columns are read (parquet column projection over HTTP), never audio.

Text normalization is the pilot's (bracket and angle tags dropped, lowercase, punctuation removed), applied to the
Latin side only: on N'Ko it would delete the nasal and length marks, which are combining characters, not \\w.
Leakage guard: a sentence sharing any word 5-gram with the tune, dev or benchmark-D Latin references is dropped, for
every source (the pilot guarded only against benchmark D, and not on the 290k pairs).

  python3 convert_corpus.py --pairs P --exclude refs.jsonl --semi semi_0.jsonl semi_1.jsonl \\
      --guard tune_refs.jsonl dev_refs.jsonl bench_D.csv --lexicon lexicon.json --out nko_corpus.jsonl
"""
import argparse, collections, csv, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latin_to_nko as L2N

TAG, ANGLE = re.compile(r'\[[^\]]*\]'), re.compile(r'<[^>]*>')
EXTRA = {'kunkado': ('RobotsMali/kunkado', 'be43c51b54962c4083b3350913d12e9317d9a46b', 'human-reviewed/train-', 'corrected-label'),
         'jeli': ('RobotsMali/jeli-asr', 'e0afc02875ac1fb4601667c309fe351e00f06aaf', 'jeli-asr-rmai/train/data-', 'bam')}


def norm(s):
    s = TAG.sub(' ', ANGLE.sub(' ', s)).lower()
    s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def grams5(s):
    w = s.split(); return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def hf_labels(repo, rev, prefix, col):
    """Label column of every parquet or Arrow-stream file under prefix. Parquet: column projection (only the label
    bytes are fetched). Arrow IPC streams (jeli) cannot be projected, so they are streamed batch by batch and only the
    label column is kept; nothing touches the disk."""
    import pyarrow as pa, pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    fs = HfFileSystem()
    files = sorted(s.rfilename for s in HfApi().dataset_info(repo, revision=rev).siblings
                   if s.rfilename.startswith(prefix) and s.rfilename.endswith(('.parquet', '.arrow')))
    for fn in files:
        with fs.open(f'datasets/{repo}@{rev}/{fn}', 'rb', block_size=8 << 20) as f:
            if fn.endswith('.parquet'): vals = pq.ParquetFile(f).read(columns=[col]).column(0).to_pylist()
            else: vals = [v for b in pa.ipc.open_stream(f) for v in b.column(col).to_pylist()]
        for j, v in enumerate(vals): yield f'{fn}:{j}', v or ''
        print(f'  {repo} {fn} {len(vals)} rows', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs'); p.add_argument('--exclude'); p.add_argument('--semi', nargs='*', default=[])
    p.add_argument('--guard', nargs='*', default=[]); p.add_argument('--lexicon'); p.add_argument('--out')
    a = p.parse_args()
    guard = set()
    for g in a.guard:
        if g.endswith('.csv'): texts = [r['text'] for r in csv.DictReader(open(g, encoding='utf-8'))]
        else: texts = [json.loads(l)['latin'] for l in open(g, encoding='utf-8')]
        for t in texts: guard |= grams5(norm(t))
    excl = {json.loads(l)['id'] for l in open(a.exclude, encoding='utf-8')} if a.exclude else set()
    att = L2N.load_attested(a.lexicon)

    def sources():
        for l in open(a.pairs, encoding='utf-8'):
            r = json.loads(l)
            if r['feat_id'] not in excl: yield 'pairs', r['feat_id'], r['latin']
        for name, (repo, rev, prefix, col) in EXTRA.items():
            for k, raw in hf_labels(repo, rev, prefix, col):
                if '__' not in raw: yield name, k, raw
        for s in a.semi:
            for l in open(s, encoding='utf-8'):
                r = json.loads(l); yield 'semi', r['id'], r['latin']

    st = collections.defaultdict(collections.Counter)
    with open(a.out, 'w', encoding='utf-8') as out:
        for src, k, raw in sources():
            la = norm(raw); c = st[src]; c['rows'] += 1
            if not la: c['empty'] += 1; continue
            if grams5(la) & guard: c['leak_dropped'] += 1; continue
            toks = la.split(); c['kept'] += 1; c['tokens'] += len(toks)
            c['attested_tokens'] += sum(1 for w in toks if L2N.attested_form(att, L2N.split_plural(w)[0]))
            out.write(json.dumps({'src': src, 'id': k, 'latin': la, 'nko': L2N.convert(la, att)}, ensure_ascii=False) + '\n')
    rep = {s: dict(c, attested_pct=round(100 * c['attested_tokens'] / max(c['tokens'], 1), 2)) for s, c in st.items()}
    json.dump(rep, open(a.out.replace('.jsonl', '.stats.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
