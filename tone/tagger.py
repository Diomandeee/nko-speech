#!/usr/bin/env python3
"""Tone tier tagger (E1 in tone/EVAL.md): segment-tier N'Ko in, one tone label per TBU out.

Adapted from Mac4 ~/Developer/nko-tone/{prep_and_baselines.py,train_tagger.py} (Program v2 task 5, 2026-10-20; see
PROVENANCE.md). What changed: the input is the segment tier the ASR emits (nasal mark, neutral length mark, gbarali
vowels restored), labels sit on TBUs only, and Baba's own writing (nicolingua-0005) gets its own dev/test split.

  python3 tagger.py splits   --v1 <dir with train/dev/test.txt> --nicolingua <dir> --out <data dir>
  python3 tagger.py baselines --data <data dir>
  python3 tagger.py train    --data <data dir> [--epochs 8]          (DEVICE, THREADS, HID, LAYERS env)
  python3 tagger.py test     --data <data dir> --ckpt tagger.pt     (TEST splits for a saved checkpoint)
  python3 tagger.py predict  --ckpt tagger.pt < segment lines        (jsonl: per TBU label + probabilities)
"""
import argparse, collections, hashlib, json, math, os, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tone_tier as T

TEST_SETS = ('wiki', 'baba')


# ---- data -------------------------------------------------------------------------------------------------------
def clean_line(s):
    s = ' '.join(s.split())
    nonsp = [ch for ch in s if not ch.isspace()]
    if len(nonsp) < 8 or sum(T.NKO(ch) for ch in nonsp) / len(nonsp) < 0.7: return None
    return s


def line_pairs(s):
    """Written line -> (segment line, [(char index in segment line, label), ...]) word by word, so gbarali never
    borrows a vowel across a word boundary."""
    seg, labs = [], []
    for w in s.split(' '):
        sw, lw = T.decompose(w)
        off = sum(len(x) + 1 for x in seg)
        k = 0
        for i, ch in enumerate(sw):
            if ch in T.TBU: labs.append((off + i, lw[k])); k += 1
        seg.append(sw)
    return ' '.join(seg), labs


def bucket(key, test=5, dev=5):
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 100
    return 'test' if h < test else 'dev' if h < test + dev else 'train'


BABA_PROSE = ('baba_mamadi_diane_monolingual_001', 'baba_mamadi_diane_monolingual_002',
              'baba_mamadi_diane_parallel_002', 'baba_mamadi_diane_parallel_003')


def cmd_splits(a):
    v1 = Path(a.v1); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rd = lambda p: [c for c in (clean_line(l) for l in open(p, encoding='utf-8')) if c]
    sp = {'train': rd(v1 / 'train.txt'), 'dev_wiki': rd(v1 / 'dev.txt'), 'test_wiki': rd(v1 / 'test.txt'),
          'dev_baba': [], 'test_baba': []}
    src = collections.Counter()
    for p in sorted(Path(a.nicolingua).glob('*.nqo_Nkoo')):
        name = p.name.split('.')[0]; lines = rd(p); src[name] = len(lines)
        if name in BABA_PROSE:                                    # blocks of 100 lines, so neighbours stay together
            for i in range(0, len(lines), 100):
                b = bucket(f'{name}:{i // 100}')
                sp['train' if b == 'train' else f'{b}_baba'] += lines[i:i + 100]
        else:
            sp['train'] += lines
    seen = {line_pairs(s)[0] for s in sp['train']}
    rep = {'sources_lines': dict(src)}
    for k in ('dev_wiki', 'test_wiki', 'dev_baba', 'test_baba'):
        before = len(sp[k]); sp[k] = list(dict.fromkeys(s for s in sp[k] if line_pairs(s)[0] not in seen))
        rep[k] = {'before_dedup': before, 'after': len(sp[k])}
    sp['train'] = list(dict.fromkeys(sp['train'])); rep['train'] = {'after': len(sp['train'])}
    for k, v in sp.items():
        (out / f'{k}.txt').write_text('\n'.join(v) + '\n', encoding='utf-8')
        rep[k]['sha256'] = hashlib.sha256((out / f'{k}.txt').read_bytes()).hexdigest()
        rep[k]['tbus'] = sum(len(line_pairs(s)[1]) for s in v)
    json.dump(rep, open(out / 'splits.json', 'w'), indent=1); print(json.dumps(rep, indent=1))


def read(data, name):
    return [l for l in (Path(data) / f'{name}.txt').read_text(encoding='utf-8').split('\n') if l]


# ---- evaluation -------------------------------------------------------------------------------------------------
def evaluate(gold_lines, pred_labels, amb):
    """pred_labels: per line, list of labels aligned with line_pairs(gold)[1]."""
    c = collections.Counter()
    for s, pl in zip(gold_lines, pred_labels):
        seg, gl = line_pairs(s)
        assert len(pl) == len(gl)
        for (_, g), p in zip(gl, pl):
            c['tbu'] += 1; c['tbu_err'] += g != p
            if g not in ('', T.ELIDE): c['marked'] += 1; c['marked_err'] += g != p
            if g == T.ELIDE or p == T.ELIDE: c['elide_any'] += 1; c['elide_err'] += g != p
        k = 0
        for gw, sw in zip(s.split(' '), seg.split(' ')):
            n = T.tbu_count(sw); lw = pl[k:k + n]; k += n
            try: pw = T.compose(sw, lw)
            except ValueError: pw = None
            ok = pw == T.written_norm(gw)
            c['words'] += 1; c['word_ok'] += ok
            if sw in amb: c['amb'] += 1; c['amb_ok'] += ok
    pct = lambda a, b: round(100 * c[a] / max(c[b], 1), 2)
    return {'tbu_error': pct('tbu_err', 'tbu'), 'marked_tbu_error': pct('marked_err', 'marked'),
            'elision_error': pct('elide_err', 'elide_any'), 'word_acc': pct('word_ok', 'words'),
            'ambiguous_word_acc': pct('amb_ok', 'amb'), 'tbus': c['tbu'], 'words': c['words'], 'ambiguous_words': c['amb']}


def train_lexicon(train):
    lex = collections.defaultdict(collections.Counter)
    for s in train:
        for w in s.split(' '):
            sw, lw = T.decompose(w); lex[sw][tuple(lw)] += 1
    return lex


def cmd_baselines(a):
    tr = read(a.data, 'train'); lex = train_lexicon(tr); amb = {k for k, v in lex.items() if len(v) >= 2}
    major = collections.defaultdict(collections.Counter)                 # (TBU char, nasal, long) -> label
    for s in tr:
        seg, gl = line_pairs(s)
        for i, g in gl: major[(seg[i], seg[i + 1:i + 2] == T.NAS, T.NEUTRAL_LONG in seg[i + 1:i + 3])][g] += 1
    mj = {k: v.most_common(1)[0][0] for k, v in major.items()}
    def maj(seg, gl): return [mj.get((seg[i], seg[i + 1:i + 2] == T.NAS, T.NEUTRAL_LONG in seg[i + 1:i + 3]), '') for i, _ in gl]
    def lexf(seg, gl):
        out = []
        for sw in seg.split(' '):
            n = T.tbu_count(sw)
            if sw in lex: out += list(lex[sw].most_common(1)[0][0])
            else:
                sub = [(i, '') for i, ch in enumerate(sw) if ch in T.TBU]; out += maj(sw, sub)
        return out
    res = {}
    for ts in TEST_SETS:
        gold = read(a.data, f'test_{ts}')
        for name, fn in (('none', lambda seg, gl: ['' for _ in gl]), ('majority', maj), ('word_lexicon', lexf)):
            preds = [fn(*line_pairs(s)) for s in gold]
            res[f'{ts}/{name}'] = evaluate(gold, preds, amb); print(ts, name, res[f'{ts}/{name}'], flush=True)
    json.dump(res, open(Path(a.data) / 'baselines.json', 'w'), indent=1)


# ---- model ------------------------------------------------------------------------------------------------------
def torch_bits():
    import torch, torch.nn as nn
    class Tagger(nn.Module):
        def __init__(s, nc, nl, e=128, h=int(os.environ.get('HID', '384')), L=int(os.environ.get('LAYERS', '3'))):
            super().__init__(); s.emb = nn.Embedding(nc, e, padding_idx=0)
            s.rnn = nn.LSTM(e, h, L, batch_first=True, bidirectional=True, dropout=0.2); s.out = nn.Linear(2 * h, nl)
        def forward(s, x): return s.out(s.rnn(s.emb(x))[0])
    return torch, nn, Tagger


def encode(lines, cid, lid, W=400):
    out = []
    for s in lines:
        seg, gl = line_pairs(s); y = [-100] * len(seg)
        for i, g in gl: y[i] = lid.get(g, -100)
        for j in range(0, len(seg), W):
            out.append(([cid.get(c, 1) for c in seg[j:j + W]], y[j:j + W]))
    return out


def predict_seg(model, segs, cid, lvocab, dev, W=400):
    """segment lines -> per line, list of (label, prob dict over labels) for each TBU, in order."""
    torch = sys.modules['torch']; model.eval(); res = []
    with torch.no_grad():
        for seg in segs:
            probs = []
            for j in range(0, len(seg), W):
                x = torch.tensor([[cid.get(c, 1) for c in seg[j:j + W]]], device=dev)
                probs += model(x)[0].softmax(-1).cpu().tolist()
            res.append([(lvocab[max(range(len(p)), key=p.__getitem__)], p) for ch, p in zip(seg, probs) if ch in T.TBU])
    model.train(); return res


def cmd_train(a):
    torch, nn, Tagger = torch_bits()
    dev = torch.device(os.environ.get('DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu'))
    torch.set_num_threads(int(os.environ.get('THREADS', '8'))); torch.manual_seed(0); random.seed(0)
    tr = read(a.data, 'train'); dv = read(a.data, 'dev_wiki') + read(a.data, 'dev_baba')
    chars = sorted({c for s in tr for c in line_pairs(s)[0]}); cvocab = ['<pad>', '<unk>'] + chars
    cid = {c: i for i, c in enumerate(cvocab)}
    lc = collections.Counter(g for s in tr for _, g in line_pairs(s)[1])
    lvocab = [l for l, n in lc.most_common() if n >= 5]; lid = {l: i for i, l in enumerate(lvocab)}
    trw = encode(tr, cid, lid); model = Tagger(len(cvocab), len(lvocab)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01); lossf = nn.CrossEntropyLoss(ignore_index=-100)
    steps = a.epochs * math.ceil(len(trw) / 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    print(f'{len(cvocab)} chars, {len(lvocab)} labels {lvocab}, {len(trw)} train windows, device {dev}', flush=True)
    def dev_err():
        preds = predict_seg(model, [line_pairs(s)[0] for s in dv], cid, lvocab, dev)
        return evaluate(dv, [[l for l, _ in p] for p in preds], set())['tbu_error']
    best, best_epoch, best_state, t0 = 1e9, 0, None, time.time()
    for ep in range(a.epochs):
        idx = list(range(len(trw))); random.shuffle(idx); idx.sort(key=lambda i: len(trw[i][0]))
        chunks = [idx[i:i + 64] for i in range(0, len(idx), 64)]; random.shuffle(chunks); tot = n = 0
        for ch in chunks:
            L = max(len(trw[i][0]) for i in ch)
            x = torch.zeros(len(ch), L, dtype=torch.long); y = torch.full((len(ch), L), -100, dtype=torch.long)
            for r, i in enumerate(ch):
                u, v = trw[i]; x[r, :len(u)] = torch.tensor(u); y[r, :len(v)] = torch.tensor(v)
            x, y = x.to(dev), y.to(dev); loss = lossf(model(x).reshape(-1, len(lvocab)), y.reshape(-1))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); n += 1
            if n % 200 == 0: print(f'  epoch {ep + 1} step {n}/{len(chunks)} loss {tot / n:.4f} ({time.time() - t0:.0f}s)', flush=True)
        e = dev_err(); print(f'epoch {ep + 1}: loss {tot / n:.4f} dev TBU error {e:.2f}% ({time.time() - t0:.0f}s)', flush=True)
        if e < best:
            best, best_epoch = e, ep + 1; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({'state': best_state, 'cvocab': cvocab, 'lvocab': lvocab, 'epoch': ep + 1, 'dev_tbu_error': best,
                        'hid': int(os.environ.get('HID', '384')), 'layers': int(os.environ.get('LAYERS', '3'))},
                       Path(a.data) / 'tagger.pt')
    model.load_state_dict(best_state)
    run_tests(model, cid, lvocab, a.data, tr, dev, {'dev_tbu_error': best, 'epoch': best_epoch})


def run_tests(model, cid, lvocab, data, tr, dev, res):
    """Scores a tagger on every TEST split and writes data/tagger_result.json (ambiguous words = 2+ labelings in train)."""
    amb = {k for k, v in train_lexicon(tr).items() if len(v) >= 2}
    for ts in TEST_SETS:
        te = read(data, f'test_{ts}')
        preds = predict_seg(model, [line_pairs(s)[0] for s in te], cid, lvocab, dev)
        res[ts] = evaluate(te, [[l for l, _ in p] for p in preds], amb); print('TEST', ts, res[ts], flush=True)
    json.dump(res, open(Path(data) / 'tagger_result.json', 'w'), indent=1)


def load_tagger(ckpt, device='cpu'):
    torch, nn, Tagger = torch_bits(); ck = torch.load(ckpt, map_location='cpu')
    m = Tagger(len(ck['cvocab']), len(ck['lvocab']), h=ck['hid'], L=ck['layers']); m.load_state_dict(ck['state'])
    return m.to(device), {c: i for i, c in enumerate(ck['cvocab'])}, ck['lvocab']


def cmd_test(a):
    """Re-scores a saved checkpoint (e.g. when training stopped before its last epoch) on the TEST splits."""
    torch = torch_bits()[0]; torch.set_num_threads(int(os.environ.get('THREADS', '8')))
    m, cid, lv = load_tagger(a.ckpt); ck = torch.load(a.ckpt, map_location='cpu')
    run_tests(m, cid, lv, a.data, read(a.data, 'train'), 'cpu', {'dev_tbu_error': ck['dev_tbu_error'], 'epoch': ck['epoch']})


def cmd_predict(a):
    m, cid, lv = load_tagger(a.ckpt)
    for line in sys.stdin:
        seg = T.nfc(line.rstrip('\n'))
        out = predict_seg(m, [seg], cid, lv, 'cpu')[0]
        print(json.dumps({'seg': seg, 'tbus': [{'label': l, 'p': {lv[i]: round(q, 4) for i, q in enumerate(p) if q > 0.01}}
                                               for l, p in out]}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('splits'); x.add_argument('--v1'); x.add_argument('--nicolingua'); x.add_argument('--out')
    x = s.add_parser('baselines'); x.add_argument('--data')
    x = s.add_parser('train'); x.add_argument('--data'); x.add_argument('--epochs', type=int, default=8)
    x = s.add_parser('test'); x.add_argument('--data'); x.add_argument('--ckpt')
    x = s.add_parser('predict'); x.add_argument('--ckpt')
    a = p.parse_args()
    {'splits': cmd_splits, 'baselines': cmd_baselines, 'train': cmd_train, 'test': cmd_test, 'predict': cmd_predict}[a.cmd](a)
