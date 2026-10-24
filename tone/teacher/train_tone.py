#!/usr/bin/env python3
"""Round 3 (train-toned/PREREG-r3.md): tone as a per-vowel decision. On top of the round-2 model (w2v-BERT encoder +
`latin` and toned `nko` CTC heads) a classifier reads each vowel's span (encoder frames pooled mean + max, plus 6 F0
numbers) and predicts none / high / low / elided with a class-weighted loss. Spans come from the E2t/E2t2 forced
alignment at train time (build_r3.py) and from the model's own greedy `nko` path at test time.

  train --init r2.pt --data r3 --anchor anchor --arm A|B|C --out run_A [--steps 4000]
  eval  --ckpt run_A/step_4000.pt --data r3 --anchor anchor --tagger tagger.pt --out eval_A.json [--no-tone]
"""
import argparse, json, os, random, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import tone_tier as T
from train_toned import SR, Anchor, build, edit, greedy, norm, score, to16k

NCLS = 4; NAMES = ['none', 'high', 'low', 'elided']; NF0 = 6
FRAME = 0.04  # encoder output frame (adapter stride 2 over 20 ms input frames)
CLS_OF = {'': 0, '߫': 1, '߯': 1, '߮': 1, '߬': 2, '߰': 2, '-': 3}


def mark_for(cls, long_):
    return ['', '߯' if long_ else '߫', '߰' if long_ else '߬', '-'][cls]


# ---------------------------------------------------------------- data
def load_r3(data, split):
    import soundfile as sf
    rows = []
    for l in open(f'{data}/index.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if (split == 'train') != (not r['heldout']): continue
        w, sr = sf.read(f'{data}/clips/{r["id"]}.flac', dtype='float32', always_2d=False)
        r['w'] = (np.clip(to16k(w, sr), -1, 1) * 32767).astype(np.int16); r['f0'] = np.load(f'{data}/f0/{r["id"]}.npy'); rows.append(r)
    return rows


def f0_feats(track, s, e):
    """6 numbers for a vowel span [s, e) seconds over a 10 ms semitone track (NaN = unvoiced)."""
    seg = track[int(round(s * 100)):max(int(round(s * 100)) + 1, int(round(e * 100)))]
    v = ~np.isnan(seg)
    if v.sum() < 2: return np.zeros(NF0, np.float32)
    x = np.arange(len(seg))[v] * 0.01; y = seg[v]; k = np.polyfit(x, y, 1)[0] if len(y) > 2 else 0.0
    n = len(y); a, b = y[:max(1, n // 3)].mean(), y[-max(1, n // 3):].mean()
    return np.array([y.mean(), k, a, b, y.max() - y.min(), v.mean()], np.float32)


def augment(w, rng):
    """train_toned.augment without the speed change (it would move the vowel spans)."""
    import scipy.signal as ss
    if rng.random() < 0.5: w = ss.sosfilt(ss.butter(6, rng.uniform(1200, 7000), 'low', fs=SR, output='sos'), w)
    if rng.random() < 0.3:
        a = rng.uniform(-0.9, 0.9); w = ss.lfilter([1, -a], [1], w) if a > 0 else ss.lfilter([1], [1, a], w)
    w = w * rng.uniform(0.1, 1.5); m = np.abs(w).max()
    return (w / m if m > 1 else w).astype(np.float32)


def units_of(rows, rng, max_sec=8.0):
    by = {}
    for r in rows: by.setdefault(r['lesson'], []).append(r)
    out = []
    for rs in by.values():
        rs = sorted(rs, key=lambda r: r['lesson_s']); i = 0
        while i < len(rs):
            k = rng.randint(3, 8); u, secs = [], 0.0
            while i < len(rs) and len(u) < k and secs + rs[i]['dur'] + 0.5 <= max_sec: u.append(rs[i]); secs += rs[i]['dur'] + 0.5; i += 1
            if not u: u = [rs[i]]; i += 1
            out.append(u)
    rng.shuffle(out); return out


def join_unit(u, rng):
    """-> (wave, toned text, latin text, [(start_s, end_s, cls)], f0 track on the unit's 10 ms grid)"""
    ws = [r['w'].astype(np.float32) / 32767 for r in u]
    rms = np.sqrt(np.mean(np.concatenate(ws) ** 2)) + 1e-6; lvl = rms * 10 ** (-rng.uniform(25, 55) / 20)
    sil = lambda s: rng.normal(0, lvl, int(s * SR)).astype(np.float32)
    parts, vows, f0s, pos = [sil(rng.uniform(0, 0.4))], [], [], 0
    f0s.append(np.full(len(parts[0]) // 160, np.nan, np.float32)); pos = len(parts[0])
    for j, (r, w) in enumerate(zip(u, ws)):
        off = pos / SR
        for v, c in zip(r['vowels'], r['cls']):
            if c >= 0 and v['start'] is not None: vows.append((off + v['start'], off + v['end'], c))
        parts.append(w); tr = r['f0'][:len(w) // 160]; f0s.append(np.pad(tr, (0, max(0, len(w) // 160 - len(tr))), constant_values=np.nan)); pos += len(w)
        g = sil(rng.uniform(0.15, 0.5) if j < len(ws) - 1 else rng.uniform(0, 0.4)); parts.append(g); f0s.append(np.full(len(g) // 160, np.nan, np.float32)); pos += len(g)
    return np.concatenate(parts), ' '.join(r['nko'] for r in u), ' '.join(r['latin'] for r in u), vows, np.concatenate(f0s)


_W = None


def make_batch(spec):
    """Worker: planned batch -> features, mask, items [(nko, latin)], vowels [(item, f0frame, f1frame, cls, f0feats)]."""
    from transformers import SeamlessM4TFeatureExtractor
    global _FE
    if '_FE' not in globals(): _FE = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    teach, anc, arows, use_f0 = _W; s, tu, au = spec; rng = np.random.default_rng(1000 + s)
    wavs, items, vows = [], [], []
    for u in tu:
        w, nk, la, vs, f0 = join_unit([teach[i] for i in u], rng); b = len(wavs); wavs.append(w); items.append((nk, la))
        for (vs0, vs1, c) in vs:
            f0_, f1_ = int(vs0 / FRAME), max(int(vs0 / FRAME) + 1, int(np.ceil(vs1 / FRAME)))
            vows.append((b, f0_, f1_, c, f0_feats(f0, vs0, vs1) if use_f0 else np.zeros(NF0, np.float32)))
    for j in au: r = arows[j]; wavs.append(anc.wav(r)); items.append((None, r['latin']))
    wavs = [augment(w, rng) for w in wavs]
    x = _FE(wavs, sampling_rate=SR, return_tensors='np', padding=True, return_attention_mask=True)
    return x['input_features'], x['attention_mask'], items, vows


# ---------------------------------------------------------------- model
def tone_head(h):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(2 * h + NF0, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, NCLS))


def pool(o, vows, dev):
    """Encoder output (B, T, H) + vowel list -> (N, 2H + NF0) classifier input."""
    import torch
    Tn = o.shape[1]; feats = []
    for b, f0_, f1_, _, ff in vows:
        f0_ = min(f0_, Tn - 1); f1_ = min(max(f1_, f0_ + 1), Tn); seg = o[b, f0_:f1_]
        feats.append(torch.cat([seg.mean(0), seg.max(0).values, torch.as_tensor(ff, device=dev, dtype=seg.dtype)]))
    return torch.stack(feats)


def load_r2(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    base = build(ck['vocab'], ck['heads']); base.load_state_dict({k: v.float() for k, v in ck['state'].items()}); return base, ck


def cmd_train(a):
    import torch, torch.nn as nn, torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup
    torch.manual_seed(0); random.seed(0); np.random.seed(0); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
    base, ck = load_r2(a.init); vocab, heads = ck['vocab'], ck['heads']; cid = {k: {c: i + 1 for i, c in enumerate(vocab[k])} for k in heads}
    model = nn.ModuleDict({'base': base, 'tone': tone_head(base.enc.config.output_hidden_size)}).to(dev)
    frozen = a.arm == 'C'
    if frozen:
        for p in model['base'].parameters(): p.requires_grad = False
    elif a.grad_ckpt: model['base'].enc.gradient_checkpointing_enable()
    teach = load_r3(a.data, 'train'); anc = Anchor(a.anchor); arows = [r for r in anc.rows if r['split'] == 'train']
    cnt = np.bincount([c for r in teach for c in r['cls'] if c >= 0], minlength=NCLS).astype(np.float64)
    cw = (cnt.sum() / np.maximum(cnt, 1)) ** 0.5; cw = torch.tensor(cw / cw.mean(), dtype=torch.float32, device=dev)
    groups = [{'params': model['tone'].parameters(), 'lr': a.lr * 10}] + ([] if frozen else [{'params': model['base'].parameters(), 'lr': a.lr}])
    opt = torch.optim.AdamW(groups, weight_decay=0.01); sch = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)
    print(f'TRAIN arm {a.arm} clips {len(teach)} ({sum(r["dur"] for r in teach) / 3600:.2f} h) vowels {int(cnt.sum())} '
          f'class counts {dict(zip(NAMES, cnt.astype(int).tolist()))} weights {[round(x, 2) for x in cw.tolist()]} anchor {len(arows)} frozen {frozen}', flush=True)
    global _W; _W = (teach, anc, arows, a.arm != 'A')
    for i, r in enumerate(teach): r['_i'] = i
    urng = random.Random(0); units = units_of(teach, urng); ui = 0; arng = random.Random(10 ** 6); aorder = list(range(len(arows))); arng.shuffle(aorder); ai = 0
    half = a.batch_seconds / 2

    def plan(s):
        nonlocal units, ui, ai
        tu, secs = [], 0.0
        while secs < half:
            if ui >= len(units): units = units_of(teach, urng); ui = 0
            u = units[ui]; ui += 1; tu.append([r['_i'] for r in u]); secs += sum(r['dur'] + 0.35 for r in u)
        au, secs = [], 0.0
        while not frozen and secs < half:  # the frozen arm trains no CTC head, so anchor rows would be wasted compute
            if ai >= len(aorder): arng.shuffle(aorder); ai = 0
            au.append(aorder[ai]); secs += arows[aorder[ai]]['dur']; ai += 1
        return s, tu, au

    import concurrent.futures as cf, multiprocessing as mp
    pool_ = cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context('fork'))
    pending = [pool_.submit(make_batch, plan(j)) for j in range(a.workers * 2)]; nxt = len(pending)
    t0 = time.time(); L = {'tone': [], 'nko': [], 'latin': []}; acc = []; step = 0; model.train()
    while step < a.steps:
        feats, mask, items, vows = pending.pop(0).result()
        if nxt < a.steps: pending.append(pool_.submit(make_batch, plan(nxt))); nxt += 1
        feats, mask = torch.from_numpy(feats).to(dev), torch.from_numpy(mask).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16), torch.set_grad_enabled(not frozen):
            o = model['base'].enc(input_features=feats, attention_mask=mask).last_hidden_state
        loss = 0
        if vows:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg = model['tone'](pool(o.detach() if frozen else o, vows, dev))
            y = torch.tensor([v[3] for v in vows], device=dev); lt = F.cross_entropy(lg.float(), y, weight=cw)
            loss = loss + lt; L['tone'].append(lt.item()); acc.append((lg.argmax(-1) == y).float().mean().item())
        if not frozen:
            od = model['base'].drop(o)
            for k, tix in (('nko', 0), ('latin', 1)):
                sel = [i for i, it in enumerate(items) if it[tix]]
                if not sel: continue
                with torch.autocast('cuda', dtype=torch.bfloat16): out = model['base'].heads[k](od[sel])
                lp = out.float().log_softmax(-1).transpose(0, 1); Tn = lp.shape[0]
                il = ((mask[sel].sum(-1) + 1) // 2).clamp(max=Tn).cpu()
                tg = [torch.tensor([cid[k][c] for c in items[i][tix] if c in cid[k]], dtype=torch.long) for i in sel]
                lk = F.ctc_loss(lp, torch.cat(tg).to(dev), il, torch.tensor([len(t) for t in tg]), blank=0, reduction='mean', zero_infinity=True)
                loss = loss + lk; L[k].append(lk.item())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step(); sch.step(); step += 1
        if step % 25 == 0 or step == 1:
            el = time.time() - t0
            print(f'step {step} ' + ' '.join(f'{k} {np.mean(v[-25:]):.3f}' for k, v in L.items() if v) + f' tone_acc {np.mean(acc[-25:]):.3f} '
                  f'lr {sch.get_last_lr()[0]:.2e} {el:.0f}s eta {el / step * (a.steps - step) / 60:.0f}m mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({'state': {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, 'heads': heads, 'vocab': vocab, 'step': step,
                        'arm': a.arm, 'args': vars(a)}, f'{a.out}/step_{step}.pt'); print('saved', f'{a.out}/step_{step}.pt', flush=True)
    print('TRAINDONE', step, f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- eval
def greedy_path(logits, vocab):
    """CTC greedy decode keeping the frame of every emitted char: [(char, frame)]."""
    out, prev = [], None
    for f, t in enumerate(logits.argmax(-1).tolist()):
        if t != 0 and t != prev: out.append((vocab[t - 1], f))
        prev = t
    return out


def hyp_spans(path, Tn):
    """Toned greedy path -> (toned word, segment string, [(f0, f1) or None per TBU of the segment string]).
    Elided vowels that decompose() restores have no emitted char: span None (class forced to elided)."""
    word = T.written_norm(''.join(c for c, _ in path).replace(' ', ''))
    seg, labs = T.decompose(word)
    emitted = [(c, f) for c, f in path if c != ' ' and not (ord(c) >= 0x07EB and ord(c) <= 0x07F3)]  # drop tone marks
    letters = [(c, f) for c, f in emitted if c not in T.DROP]
    vf = [(i, f) for i, (c, f) in enumerate(letters) if c in T.TBU]
    spans, k = [], 0
    for lab in labs:
        if lab == '-' : spans.append(None); continue
        if k >= len(vf): spans.append(None); continue
        i, f = vf[k]; k += 1; nxt = letters[i + 1][1] if i + 1 < len(letters) else Tn
        spans.append((f, max(f + 1, nxt)))
    return word, seg, spans


def align_units(ref, hyp):
    """Edit alignment of two segment strings by unit; -> [(i, j)] matched/substituted unit pairs."""
    R = [u[0] for u in T.seg_units(ref)]; Hy = [u[0] for u in T.seg_units(hyp)]
    n, m = len(R), len(Hy); D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (R[i - 1] != Hy[j - 1]))
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if D[i, j] == D[i - 1, j - 1] + (R[i - 1] != Hy[j - 1]): pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1: i -= 1
        else: j -= 1
    return pairs[::-1], R, Hy


def tbu_index(seg):
    """unit index -> TBU ordinal for the TBUs of a segment string."""
    out, k = {}, 0
    for i, u in enumerate(T.seg_units(seg)):
        if u[0] in T.TBU: out[i] = k; k += 1
    return out


def tone_score(items):
    """items: [(ref_seg, ref_cls, hyp_seg, hyp_cls, marked)] -> aligned-vowel accuracy, per class, macro-F1, marked subset."""
    def agg(its):
        conf = np.zeros((NCLS, NCLS), int)
        for rs, rc, hs, hc, _ in its:
            pairs, _, _ = align_units(rs, hs); ri, hi = tbu_index(rs), tbu_index(hs)
            for i, j in pairs:
                if i in ri and j in hi and rc[ri[i]] >= 0 and 0 <= hc[hi[j]] < NCLS: conf[rc[ri[i]], hc[hi[j]]] += 1
        n = conf.sum(); tp = np.diag(conf); prec = tp / np.maximum(conf.sum(0), 1); rec = tp / np.maximum(conf.sum(1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9); present = conf.sum(1) > 0
        return {'aligned_vowels': int(n), 'acc': float(tp.sum() / max(n, 1)), 'macro_f1': float(f1[present].mean()) if present.any() else 0.0,
                'per_class': {NAMES[c]: {'n': int(conf[c].sum()), 'recall': float(rec[c]), 'precision': float(prec[c])} for c in range(NCLS)},
                'confusion': conf.tolist()}
    return {'all': agg(items), 'marked': agg([x for x in items if x[4]]), 'unmarked': agg([x for x in items if not x[4]])}


def cmd_eval(a):
    import torch, torch.nn as nn
    from transformers import SeamlessM4TFeatureExtractor
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); vocab, heads = ck['vocab'], ck['heads']
    base = build(vocab, heads); has_tone = any(k.startswith('tone.') for k in ck['state'])
    if has_tone:
        model = nn.ModuleDict({'base': base, 'tone': tone_head(base.enc.config.output_hidden_size)}); model.load_state_dict({k: v.float() for k, v in ck['state'].items()})
    else:
        base.load_state_dict({k: v.float() for k, v in ck['state'].items()}); model = nn.ModuleDict({'base': base})
    model = model.cuda().eval(); fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    held = load_r3(a.data, 'heldout'); use_f0 = has_tone and ck.get('arm') != 'A'
    import tagger as TG; tm, tcid, tlv = TG.load_tagger(a.tagger)

    def run(w):
        x = fe([w], sampling_rate=SR, return_tensors='pt', return_attention_mask=True)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            o = model['base'].enc(input_features=x['input_features'].cuda(), attention_mask=x['attention_mask'].cuda()).last_hidden_state
            lg = {k: hd(o)[0].float() for k, hd in model['base'].heads.items()}
        return o, lg

    def classify(o, spans, track):
        vows = [(0, s[0], s[1], 0, f0_feats(track, s[0] * FRAME, s[1] * FRAME) if use_f0 else np.zeros(NF0, np.float32)) for s in spans if s]
        pred = []
        if vows:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): p = model['tone'](pool(o, vows, 'cuda')).argmax(-1).tolist()
        else: p = []
        k = 0
        for s in spans:
            if s is None: pred.append(3)
            else: pred.append(p[k]); k += 1
        return pred

    def tagger_cls(seg):
        try: return [CLS_OF.get(l, 0) for l, _ in TG.predict_seg(tm, [seg], tcid, tlv, 'cpu')[0]]
        except Exception: return [0] * len(tbu_index(seg))

    def compose(seg, cls):
        longs = [u[2] for u in T.seg_units(seg) if u[0] in T.TBU]
        try: return T.compose(seg, [mark_for(c, l) for c, l in zip(cls, longs)])
        except Exception: return seg

    sys_items = {'classifier': [], 'ctc_marks': [], 'tagger': [], 'oracle_spans': []}; cont = {'classifier': [], 'ctc_marks': []}; hyps = []; dump = {}
    for r in held:
        o, lg = run(r['w'].astype(np.float32) / 32767); Tn = o.shape[1]
        path = greedy_path(lg['nko'], vocab['nko']); word, seg, spans = hyp_spans(path, Tn)
        if a.dump_logits: dump[r['id']] = lg['nko'].log_softmax(-1).cpu().numpy().astype(np.float16)
        ctc_cls = [CLS_OF.get(l, 0) for l in T.decompose(word)[1]]; ref_cls = r['cls']
        sys_items['ctc_marks'].append((r['seg'], ref_cls, seg, ctc_cls, r['marked'])); sys_items['tagger'].append((r['seg'], ref_cls, seg, tagger_cls(seg), r['marked']))
        cont['ctc_marks'].append((r['nko'], word, r['marked'])); rec = {'id': r['id'], 'ref': r['nko'], 'marked': r['marked'], 'ctc': word}
        if has_tone:
            cls = classify(o, spans, r['f0']); sys_items['classifier'].append((r['seg'], ref_cls, seg, cls, r['marked']))
            comp = compose(seg, cls); cont['classifier'].append((r['nko'], comp, r['marked'])); rec['classifier'] = comp
            ospans = [((int(v['start'] / FRAME), max(int(v['start'] / FRAME) + 1, int(np.ceil(v['end'] / FRAME)))) if v['start'] is not None else None) for v in r['vowels']]
            sys_items['oracle_spans'].append((r['seg'], ref_cls, r['seg'], classify(o, ospans, r['f0']), r['marked']))
        hyps.append(rec)
    res = {'ckpt': a.ckpt, 'arm': ck.get('arm'), 'step': ck.get('step'), 'heldout_hits': len(held), 'heldout_lessons': len({r['lesson'] for r in held}),
           'tone': {k: tone_score(v) for k, v in sys_items.items() if v}, 'round2_metrics': {k: score(v) for k, v in cont.items() if v}}
    anc = Anchor(a.anchor); te, tl = 0, 0
    for r in [r for r in anc.rows if r['split'] == 'test']:
        h = norm(greedy(run(anc.wav(r))[1]['latin'], vocab['latin'])); te += edit(r['latin'], h); tl += len(r['latin'])
    res['afvoices_test_latin_cer'] = te / max(1, tl)
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)
    if a.dump_logits: np.savez_compressed(a.dump_logits, vocab=np.array(vocab['nko'], dtype=object), **dump)
    with open(a.out.replace('.json', '_hyps.jsonl'), 'w', encoding='utf-8') as f:
        for h in hyps: f.write(json.dumps(h, ensure_ascii=False) + '\n')
    print('EVAL', json.dumps({k: {g: round(v[g]['acc'], 3) for g in ('all', 'marked')} for k, v in res['tone'].items()}), 'latinCER', round(res['afvoices_test_latin_cer'], 4), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('train'); x.add_argument('--init'); x.add_argument('--data'); x.add_argument('--anchor'); x.add_argument('--arm', choices='ABC')
    x.add_argument('--out'); x.add_argument('--steps', type=int, default=4000); x.add_argument('--lr', type=float, default=2e-5); x.add_argument('--warmup', type=int, default=200)
    x.add_argument('--batch-seconds', type=float, default=100); x.add_argument('--save-every', type=int, default=1000); x.add_argument('--workers', type=int, default=24)
    x.add_argument('--grad-ckpt', type=int, default=1)
    x = s.add_parser('eval'); x.add_argument('--ckpt'); x.add_argument('--data'); x.add_argument('--anchor'); x.add_argument('--tagger'); x.add_argument('--out')
    x.add_argument('--dump-logits', default='')
    a = p.parse_args(); {'train': cmd_train, 'eval': cmd_eval}[a.cmd](a)
