#!/usr/bin/env python3
"""Toned N'Ko recognizer from Baba's teacher hits (see train-toned/PREREG.md). Starts from T1 (w2v-BERT 2.0 + adapter +
`latin` CTC head, nko-encoder-pilot run_T1/final.pt), adds a `nko` CTC head over the toned characters as written on
Baba's slides, and keeps `latin` alive with RobotsMali/afvoices human-corrected rows (latin loss only).

Teacher clips are single words (~1 s), so a training unit joins 3-8 clips of one lesson in time order with short
noise-floor pauses; its targets are the words joined by spaces. Batches are ~half teacher units, ~half afvoices rows
by seconds. Model code is copied from nko-encoder-pilot/train_w2vbert.py so T1's state dict loads unchanged.

  prep-anchor --labels af_labels.jsonl --shards 10 --test 1000 --out anchor     (afvoices train + test, 16 kHz int16)
  train  --init final.pt --teacher r1[,r2] --anchor anchor --steps 6000 --out run [--resume run/step_N.pt]
  eval   --ckpt run/step_6000.pt --teacher r1 --anchor anchor --out eval.json [--baseline --tagger tagger.pt]
"""
import argparse, glob, io, json, os, random, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'labels'))
import tone_tier as T

TAG = re.compile(r'\[[^\]]*\]')
SR = 16000


def norm(s):
    s = TAG.sub(' ', s).lower(); s = re.sub(r'[^\w\s]', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def to16k(w, sr):
    if w.ndim > 1: w = w.mean(1)
    if sr != SR:
        import scipy.signal as ss, math
        g = math.gcd(sr, SR); w = ss.resample_poly(w, SR // g, sr // g)
    return w.astype(np.float32)


# ---------------------------------------------------------------- anchor data (afvoices)
def cmd_prep_anchor(a):
    from huggingface_hub import hf_hub_download, HfApi
    import pyarrow.parquet as pq, soundfile as sf
    AF = ('RobotsMali/afvoices', '68f1d6873a92cb08b1dc8e4a5704cbdeb939f582')
    lab = {}
    for l in open(a.labels, encoding='utf-8'):
        r = json.loads(l)
        if not r.get('val'): lab[r['id']] = norm(r['latin'])
    sib = [s.rfilename for s in HfApi().dataset_info(AF[0], revision=AF[1]).siblings]
    train = sorted(s for s in sib if s.startswith('human-corrected/train-'))[:a.shards]
    test = sorted(s for s in sib if s.startswith('human-corrected/test-'))
    os.makedirs(a.out, exist_ok=True)
    f = open(f'{a.out}/audio.i16', 'wb'); pos = 0; index = []

    def put(rid, w, text, split):
        nonlocal pos
        x = (np.clip(w, -1, 1) * 32767).astype(np.int16); f.write(x.tobytes())
        index.append({'id': rid, 'off': pos, 'n': len(x), 'dur': len(x) / SR, 'latin': text, 'split': split}); pos += len(x)

    idx = 0  # global row index across train shards in order, as train_w2vbert.cmd_prep numbers them
    for sh in train:
        t = pq.read_table(hf_hub_download(AF[0], sh, repo_type='dataset', revision=AF[1]))
        for j, au in enumerate(t.column('audio').to_pylist()):
            rid = f'af_human_corrected_{idx:06d}'; idx += 1
            if rid not in lab or not lab[rid]: continue
            w, sr = sf.read(io.BytesIO(au['bytes']), dtype='float32', always_2d=False); w = to16k(w, sr)
            if len(w) <= 16 * SR: put(rid, w, lab[rid], 'train')
        print('train', sh, idx, len(index), f'{pos / SR / 3600:.1f} h', flush=True)
    ntest = 0
    for sh in test:
        t = pq.read_table(hf_hub_download(AF[0], sh, repo_type='dataset', revision=AF[1]))
        tcol = next(c for c in ('text', 'transcription', 'sentence', 'transcript') if c in t.column_names)
        for j, (au, tx) in enumerate(zip(t.column('audio').to_pylist(), t.column(tcol).to_pylist())):
            if ntest >= a.test: break
            w, sr = sf.read(io.BytesIO(au['bytes']), dtype='float32', always_2d=False); w = to16k(w, sr)
            if len(w) <= 16 * SR and norm(tx or ''): put(f'af_test_{sh[-24:-8]}_{j:05d}', w, norm(tx), 'test'); ntest += 1
        if ntest >= a.test: break
    f.close()
    with open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as g:
        for r in index: g.write(json.dumps(r, ensure_ascii=False) + '\n')
    tr = [r for r in index if r['split'] == 'train']
    print(f'ANCHOR train {len(tr)} rows {sum(r["dur"] for r in tr) / 3600:.1f} h, test {ntest} (column {tcol})', flush=True)


def cmd_prep_kdev(a):
    """The 600-clip out-of-domain Latin dev set T1 was scored on (nko-encoder-pilot lm/dev_refs.jsonl: kunkado
    human-reviewed TEST split, ids kdev_<shard>_<row>), rebuilt in Anchor format with split 'test'."""
    from huggingface_hub import hf_hub_download, HfApi
    import pyarrow.parquet as pq, soundfile as sf
    repo, rev, prefix = 'RobotsMali/kunkado', 'be43c51b54962c4083b3350913d12e9317d9a46b', 'human-reviewed/test-'
    refs = [json.loads(l) for l in open(a.refs, encoding='utf-8')]
    files = {fn.split('-')[-3]: fn for fn in (s.rfilename for s in HfApi().dataset_info(repo, revision=rev).siblings)
             if fn.startswith(prefix)}
    os.makedirs(a.out, exist_ok=True); f = open(f'{a.out}/audio.i16', 'wb'); pos = 0; index = []; cache = {}
    for r in refs:
        _, sh, row = r['id'].split('_')
        if sh not in cache:
            cache = {sh: pq.read_table(hf_hub_download(repo, files[sh], repo_type='dataset', revision=rev), columns=['audio']).column(0)}
        au = cache[sh][int(row)].as_py(); w, sr = sf.read(io.BytesIO(au['bytes']), dtype='float32', always_2d=False)
        x = (np.clip(to16k(w, sr), -1, 1) * 32767).astype(np.int16); f.write(x.tobytes())
        index.append({'id': r['id'], 'off': pos, 'n': len(x), 'dur': len(x) / SR, 'latin': norm(r['latin']), 'split': 'test'}); pos += len(x)
    f.close()
    with open(f'{a.out}/index.jsonl', 'w', encoding='utf-8') as g:
        for r in index: g.write(json.dumps(r, ensure_ascii=False) + '\n')
    bad = sum(abs(r['dur'] - x['dur']) > 0.05 for r, x in zip(index, refs))
    print(f'KDEV {len(index)} clips, {pos / SR / 3600:.2f} h, duration mismatches vs dev_refs: {bad}', flush=True)


class Anchor:
    def __init__(self, d):
        self.m = np.memmap(f'{d}/audio.i16', dtype=np.int16, mode='r')
        self.rows = [json.loads(l) for l in open(f'{d}/index.jsonl', encoding='utf-8')]

    def wav(self, r): return self.m[r['off']:r['off'] + r['n']].astype(np.float32) / 32767


# ---------------------------------------------------------------- teacher clips
def load_teacher(dirs, split):
    import soundfile as sf
    rows = []
    for d in dirs:
        for l in open(f'{d}/index.jsonl', encoding='utf-8'):
            r = json.loads(l)
            if (split == 'train') != (not r['heldout']): continue
            w, sr = sf.read(f'{d}/clips/{r["id"]}.flac', dtype='float32', always_2d=False)
            r['w'] = (np.clip(to16k(w, sr), -1, 1) * 32767).astype(np.int16); rows.append(r)
    return rows


def teacher_units(rows, rng, max_sec=8.0):
    """Shuffled list of units: 3-8 time-ordered clips of one lesson, joined with pauses, under max_sec."""
    by = {}
    for r in rows: by.setdefault(r['lesson'], []).append(r)
    units = []
    for les, rs in by.items():
        rs = sorted(rs, key=lambda r: r['start_s']); i = 0
        while i < len(rs):
            k = rng.randint(3, 8); u = []; secs = 0.0
            while i < len(rs) and len(u) < k and secs + rs[i]['dur'] + 0.5 <= max_sec:
                u.append(rs[i]); secs += rs[i]['dur'] + 0.5; i += 1
            if not u: u = [rs[i]]; i += 1
            units.append(u)
    rng.shuffle(units); return units


def join_unit(u, rng):
    ws = [r['w'].astype(np.float32) / 32767 for r in u]
    rms = np.sqrt(np.mean(np.concatenate(ws) ** 2)) + 1e-6; lvl = rms * 10 ** (-rng.uniform(25, 55) / 20)
    sil = lambda s: rng.normal(0, lvl, int(s * SR)).astype(np.float32)
    parts = [sil(rng.uniform(0, 0.4))]
    for j, w in enumerate(ws):
        parts.append(w); parts.append(sil(rng.uniform(0.15, 0.5) if j < len(ws) - 1 else rng.uniform(0, 0.4)))
    return np.concatenate(parts), ' '.join(r['nko'] for r in u), ' '.join(r['latin'] for r in u)


def augment(w, rng):
    """train_w2vbert.augment (low-pass, tilt, speed, gain), speed via resample_poly instead of librosa."""
    import scipy.signal as ss
    if rng.random() < 0.5:
        w = ss.sosfilt(ss.butter(6, rng.uniform(1200, 7000), 'low', fs=SR, output='sos'), w)
    if rng.random() < 0.3:
        a = rng.uniform(-0.9, 0.9)
        w = ss.lfilter([1, -a], [1], w) if a > 0 else ss.lfilter([1], [1, a], w)
    if rng.random() < 0.3:
        up = int(round(100 * rng.uniform(0.9, 1.1))); w = ss.resample_poly(w, up, 100)
    w = w * rng.uniform(0.1, 1.5); m = np.abs(w).max()
    if m > 1: w = w / m
    return w.astype(np.float32)


# ---------------------------------------------------------------- model (train_w2vbert.build)
def build(vocab, heads):
    import torch.nn as nn
    from transformers import Wav2Vec2BertModel

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.enc = Wav2Vec2BertModel.from_pretrained('facebook/w2v-bert-2.0', layerdrop=0.0, mask_time_prob=0.05,
                                                      add_adapter=True, adapter_stride=2, num_adapter_layers=1)
            h = s.enc.config.output_hidden_size; s.drop = nn.Dropout(0.1)
            s.heads = nn.ModuleDict({k: nn.Linear(h, len(vocab[k]) + 1) for k in heads})
        def forward(s, feats, mask):
            o = s.drop(s.enc(input_features=feats, attention_mask=mask).last_hidden_state)
            return {k: hd(o) for k, hd in s.heads.items()}
    return M()


def greedy(logits, vocab):
    out, prev = [], None
    for t in logits.argmax(-1).tolist():
        if t != 0 and t != prev: out.append(vocab[t - 1])
        prev = t
    return ''.join(out)


def edit(a, b):
    if a == b: return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1): nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


def load_ckpt(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = build(ck['vocab'], ck['heads']); m.load_state_dict({k: v.float() for k, v in ck['state'].items()})
    return m, ck


# ---------------------------------------------------------------- train
_W, _FE = None, None  # (teacher rows, Anchor, anchor train rows), inherited by forked workers; feature extractor


def make_batch(spec):
    """Worker: planned batch -> (input_features, attention_mask, [(nko text or None, latin text)])."""
    global _FE
    if _FE is None:
        from transformers import SeamlessM4TFeatureExtractor
        _FE = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    teach, anc, arows = _W; s, tu, au = spec
    brng = np.random.default_rng(1000 + s); wavs, items = [], []
    for u in tu:
        w, nk, la = join_unit([teach[i] for i in u], brng); wavs.append(w); items.append((None, nk, la))
    for j in au:
        r = arows[j]; wavs.append(anc.wav(r)); items.append((None, None, r['latin']))
    wavs = [augment(w, brng) for w in wavs]
    x = _FE(wavs, sampling_rate=SR, return_tensors='np', padding=True, return_attention_mask=True)
    return x['input_features'], x['attention_mask'], items


def cmd_train(a):
    import torch, torch.nn.functional as F
    from transformers import SeamlessM4TFeatureExtractor, get_cosine_schedule_with_warmup
    torch.manual_seed(0); random.seed(0); np.random.seed(0); dev = 'cuda'
    os.makedirs(a.out, exist_ok=True)
    teach = load_teacher(a.teacher.split(','), 'train'); anc = Anchor(a.anchor)
    arows = [r for r in anc.rows if r['split'] == 'train']
    t1 = torch.load(a.init, map_location='cpu', weights_only=False)
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu', weights_only=False); vocab = ck['vocab']
    else:
        chars = sorted({c for r in teach for c in r['nko']} | {' '}); vocab = {'latin': t1['vocab']['latin'], 'nko': chars}
    heads = a.heads.split(','); cid = {k: {c: i + 1 for i, c in enumerate(vocab[k])} for k in heads}
    model = build(vocab, heads)
    if a.resume:
        model.load_state_dict({k: v.float() for k, v in ck['state'].items()}); step0 = ck['step']
    else:
        miss, unex = model.load_state_dict({k: v.float() for k, v in t1['state'].items()}, strict=False)
        assert not unex and all(k.startswith('heads.nko') for k in miss), (miss, unex); step0 = 0
    model = model.to(dev); model.enc.gradient_checkpointing_enable()
    head_p = [p for n, p in model.named_parameters() if n.startswith('heads.nko')]
    rest = [p for n, p in model.named_parameters() if not n.startswith('heads.nko')]
    groups = [{'params': rest, 'lr': a.lr}] + ([{'params': head_p, 'lr': a.lr * a.head_lr_mult}] if head_p else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sch = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)
    op = os.path.join(os.path.dirname(a.resume), 'opt_latest.pt') if a.resume else ''
    if op and os.path.exists(op) and not a.new_data:
        oc = torch.load(op, map_location='cpu', weights_only=False)
        if oc['step'] == step0: opt.load_state_dict(oc['opt']); print('optimizer state restored', flush=True)
        del oc
    for _ in range(step0): sch.step()
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    print(f'TRAIN teacher clips {len(teach)} ({sum(r["dur"] for r in teach) / 3600:.2f} h, {a.teacher}), anchor rows '
          f'{len(arows)} ({sum(r["dur"] for r in arows) / 3600:.1f} h), nko vocab {len(vocab["nko"])}, from step {step0}', flush=True)
    # batches are planned here (which clips, which anchor rows, seed) and built in worker processes, a.workers ahead
    for i, r in enumerate(teach): r['_i'] = i
    urng = random.Random(step0); units = teacher_units(teach, urng); ui = 0
    arng = random.Random(10 ** 6 + step0); aorder = list(range(len(arows))); arng.shuffle(aorder); ai = 0
    half = a.batch_seconds / 2

    def plan(s):
        nonlocal units, ui, ai
        tu, secs = [], 0.0
        while secs < half:  # unit length ~ clip durations + <= 0.5 s pause per clip
            if ui >= len(units): units = teacher_units(teach, urng); ui = 0
            u = units[ui]; ui += 1; tu.append([r['_i'] for r in u]); secs += sum(r['dur'] + 0.35 for r in u)
        au, secs = [], 0.0
        while secs < half:
            if ai >= len(aorder): arng.shuffle(aorder); ai = 0
            au.append(aorder[ai]); secs += arows[aorder[ai]]['dur']; ai += 1
        return s, tu, au

    global _W; _W = (teach, anc, arows)
    import concurrent.futures as cf, multiprocessing as mp
    pool = cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context('fork'))
    pending = [pool.submit(make_batch, plan(step0 + j)) for j in range(a.workers * 2)]; nxt = step0 + len(pending)
    t0 = time.time(); losses = {k: [] for k in heads}; step = step0
    model.train()
    while step < a.steps:
        feats, mask, items = pending.pop(0).result()
        if nxt < a.steps: pending.append(pool.submit(make_batch, plan(nxt))); nxt += 1
        feats, mask = torch.from_numpy(feats).to(dev), torch.from_numpy(mask).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(feats, mask)
        loss = 0
        for k, tix in (('latin', 2), ('nko', 1)):
            if k not in heads: continue
            sel = [i for i, it in enumerate(items) if it[tix]]
            lp = out[k][sel].float().log_softmax(-1).transpose(0, 1); Tn = lp.shape[0]
            il = ((mask[sel].sum(-1) + 1) // 2).clamp(max=Tn).cpu()
            tg = [torch.tensor([cid[k][c] for c in items[i][tix] if c in cid[k]], dtype=torch.long) for i in sel]
            lk = F.ctc_loss(lp, torch.cat(tg).to(dev), il, torch.tensor([len(t) for t in tg]), blank=0,
                            reduction='mean', zero_infinity=True)
            loss = loss + lk; losses[k].append(lk.item())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); step += 1
        if step % 25 == 0 or step == step0 + 1:
            el = time.time() - t0; rate = el / (step - step0)
            print(f'step {step} ' + ' '.join(f'{k} {np.mean(losses[k][-25:]):.3f}' for k in heads) + ' '
                  f'lr {sch.get_last_lr()[0]:.2e} {el:.0f}s eta {rate * (a.steps - step) / 60:.0f}m '
                  f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
        if step % a.save_every == 0 or step == a.steps:
            p = f'{a.out}/step_{step}.pt'
            torch.save({'state': {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, 'heads': heads,
                        'vocab': vocab, 'step': step, 'args': vars(a)}, p)
            torch.save({'opt': opt.state_dict(), 'step': step}, f'{a.out}/opt_latest.pt')
            print('saved', p, flush=True)
    print('TRAINDONE', step, f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- eval
def tone_err(ref, hyp):
    """(wrong TBUs, ref TBUs, matched?) for one word pair, per PREREG metric 4."""
    rs, rl = T.decompose(ref); hs, hl = T.decompose(hyp)
    if len(rl) != len(hl): return len(rl), len(rl), False
    return sum(x != y for x, y in zip(rl, hl)), len(rl), True


def score(pairs):
    """pairs: [(ref, hyp, marked)] -> PREREG metrics 1-4, overall and split by marked/unmarked."""
    def agg(ps):
        if not ps: return {}
        n = len(ps); ce = sum(edit(r, h) for r, h, _ in ps); cl = sum(len(r) for r, _, _ in ps)
        se = sum(edit(T.decompose(r)[0], T.decompose(h)[0]) for r, h, _ in ps); sl = sum(len(T.decompose(r)[0]) for r, _, _ in ps)
        te = [tone_err(r, h) for r, h, _ in ps]; mt = [x for x in te if x[2]]
        return {'n': n, 'word_acc': sum(r == h for r, h, _ in ps) / n, 'toned_cer': ce / cl, 'untoned_cer': se / sl,
                'tone_err_all': sum(x[0] for x in te) / max(1, sum(x[1] for x in te)),
                'tone_err_matched': sum(x[0] for x in mt) / max(1, sum(x[1] for x in mt)),
                'tbu_count_match_share': len(mt) / n}
    return {'all': agg(pairs), 'marked': agg([p for p in pairs if p[2]]), 'unmarked': agg([p for p in pairs if not p[2]])}


def cmd_eval(a):
    import torch
    from transformers import SeamlessM4TFeatureExtractor
    model, ck = load_ckpt(a.ckpt); dev = a.device; model = model.to(dev).eval(); vocab = ck['vocab']
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    held = load_teacher(a.teacher.split(','), 'heldout') if a.teacher else []; anc = Anchor(a.anchor)
    test = [r for r in anc.rows if r['split'] == 'test']

    def run(w):
        x = fe([w], sampling_rate=SR, return_tensors='pt', return_attention_mask=True)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            o = model(x['input_features'].to(dev), x['attention_mask'].to(dev))
        return {k: v[0].float() for k, v in o.items()}

    res = {'ckpt': a.ckpt, 'step': ck.get('step', ck.get('steps')), 'heldout_lessons': len({r['lesson'] for r in held})}
    hyps = []
    for r in held:
        o = run(r['w'].astype(np.float32) / 32767)
        hyps.append({'id': r['id'], 'ref': r['nko'], 'marked': r['marked'], 'latin_hyp': norm(greedy(o['latin'], vocab['latin'])),
                     'nko_hyp': T.nfc(greedy(o['nko'], vocab['nko']).strip()) if 'nko' in o else None})
    if 'nko' in ck['heads']:
        res['model'] = score([(h['ref'], h['nko_hyp'], h['marked']) for h in hyps])
    if a.baseline:
        import latin_to_nko as L2N, tagger as TG
        b0 = [(h['ref'], T.nfc(' '.join(L2N.word_to_nko(w) for w in h['latin_hyp'].split())), h['marked']) for h in hyps]
        res['B0_latin_to_nko'] = score(b0)
        tm, tcid, tlv = TG.load_tagger(a.tagger)
        b1 = []
        for ref, seg, mk in b0:
            try:
                labs = [l for l, _ in TG.predict_seg(tm, [seg], tcid, tlv, 'cpu')[0]]; hyp = T.compose(seg, labs)
            except Exception:
                hyp = seg
            b1.append((ref, hyp, mk))
        res['B1_tagger'] = score(b1)
        for h, (_, b0h, _), (_, b1h, _) in zip(hyps, b0, b1): h['b0'] = b0h; h['b1'] = b1h
    te, tl = 0, 0
    for r in test:
        h = norm(greedy(run(anc.wav(r))['latin'], vocab['latin'])); te += edit(r['latin'], h); tl += len(r['latin'])
    res['afvoices_test_latin_cer'] = te / max(1, tl); res['afvoices_test_n'] = len(test)
    for extra in [x for x in a.latin_sets.split(',') if x]:  # more Latin test sets in Anchor format (split 'test')
        ex = Anchor(extra); te, tl, we, wl = 0, 0, 0, 0
        for r in [r for r in ex.rows if r['split'] == 'test']:
            h = norm(greedy(run(ex.wav(r))['latin'], vocab['latin']))
            te += edit(r['latin'], h); tl += len(r['latin']); we += edit(r['latin'].split(), h.split()); wl += len(r['latin'].split())
        res[f'latin_{os.path.basename(extra.rstrip("/"))}'] = {'cer': te / max(1, tl), 'wer': we / max(1, wl), 'n': len(ex.rows)}
    if a.bench_csv:  # MALIBA-AI bambara-asr-benchmark predictions (references are not public; leaderboard scores them)
        import csv, pyarrow.parquet as pq, soundfile as sf
        from huggingface_hub import hf_hub_download
        t = pq.read_table(hf_hub_download('MALIBA-AI/bambara-asr-benchmark', 'eval/eval-00000-of-00001.parquet', repo_type='dataset'))
        with open(a.bench_csv, 'w', newline='', encoding='utf-8') as f:
            wr = csv.writer(f); wr.writerow(['id', 'text'])
            for rid, au in zip(t.column('id').to_pylist(), t.column('audio').to_pylist()):
                w, sr = sf.read(io.BytesIO(au['bytes']), dtype='float32', always_2d=False); w = to16k(w, sr)
                hyp = [greedy(run(w[s:s + 28 * SR])['latin'], vocab['latin']) for s in range(0, len(w), 28 * SR)]
                wr.writerow([rid, norm(' '.join(hyp))])
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)
    with open(a.out.replace('.json', '_hyps.jsonl'), 'w', encoding='utf-8') as f:
        for h in hyps: f.write(json.dumps(h, ensure_ascii=False) + '\n')
    print('EVAL', json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('prep-anchor'); x.add_argument('--labels'); x.add_argument('--out')
    x.add_argument('--shards', type=int, default=10); x.add_argument('--test', type=int, default=1000)
    x = s.add_parser('prep-kdev'); x.add_argument('--refs'); x.add_argument('--out')
    x = s.add_parser('train'); x.add_argument('--init'); x.add_argument('--teacher'); x.add_argument('--anchor')
    x.add_argument('--out'); x.add_argument('--steps', type=int, default=6000); x.add_argument('--lr', type=float, default=5e-5)
    x.add_argument('--head-lr-mult', type=float, default=10.0); x.add_argument('--warmup', type=int, default=300)
    x.add_argument('--batch-seconds', type=float, default=100); x.add_argument('--save-every', type=int, default=1000)
    x.add_argument('--resume', default=''); x.add_argument('--new-data', type=int, default=0)
    x.add_argument('--workers', type=int, default=12); x.add_argument('--heads', default='latin,nko')
    x = s.add_parser('eval'); x.add_argument('--ckpt'); x.add_argument('--teacher'); x.add_argument('--anchor')
    x.add_argument('--out'); x.add_argument('--baseline', type=int, default=0); x.add_argument('--tagger', default='')
    x.add_argument('--device', default='cuda'); x.add_argument('--latin-sets', default=''); x.add_argument('--bench-csv', default='')
    a = p.parse_args()
    {'prep-anchor': cmd_prep_anchor, 'prep-kdev': cmd_prep_kdev, 'train': cmd_train, 'eval': cmd_eval}[a.cmd](a)
