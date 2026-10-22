#!/usr/bin/env python3
"""N'Ko line OCR with tone marks (R1-c in docs/PLAN.md). No N'Ko OCR exists locally (tesseract has no nqo model,
Apple Vision has no N'Ko), so we train one: synthetic lines rendered from our own toned text (tone/tagger.py splits)
in every freely licensed N'Ko font we have (tone/ocr/FONTS.md), degraded to look like a 680p screen recording, read by a CNN + BiLSTM with CTC.

N'Ko is right to left: line images are flipped horizontally so the network reads in logical (code point) order.
Targets are NFC code points, tone marks included, so OCR output feeds tone/tone_tier.py directly.

  python3 ocr.py render  --text train.txt --fonts fonts/ --n 200000 --out synth/   (pickled shards of uint8 arrays)
  python3 ocr.py train   --synth synth/ --out ocr.pt [--steps 30000]
  python3 ocr.py eval    --ckpt ocr.pt --gt-dir dataset/                  (koussedia *.png + *.gt.txt, held out)
  python3 ocr.py frames  --ckpt ocr.pt --frames frames/ --lexicon words.txt --out slides.jsonl [--region auto]
"""
import argparse, glob, io, json, math, os, pickle, random, sys, time, unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

H = 40                                   # model input height (px)
VOCAB = [chr(c) for c in range(0x07C0, 0x0800) if unicodedata.category(chr(c))[0] != 'C'] + \
        list(' .,:;!?"()-«»/0123456789')
CID = {c: i + 1 for i, c in enumerate(VOCAB)}         # 0 = blank


def nfc(s): return unicodedata.normalize('NFC', s)


def encode_text(s): return [CID[c] for c in nfc(s) if c in CID]


def decode_ids(ids):
    out, prev = [], 0
    for t in ids:
        if t != prev and t != 0: out.append(VOCAB[t - 1])
        prev = t
    return ''.join(out)


# ---- rendering --------------------------------------------------------------------------------------------------
def load_fonts(d):
    """[(path, variation weight or None, covered code points)] for every .ttf/.otf in d; variable fonts get several
    weights. A line is only ever rendered in a font that covers all of its characters (DejaVu lacks ߨ ߩ ߪ, and a
    missing glyph would teach the model that an empty box reads as the letter)."""
    from fontTools.ttLib import TTFont
    out = []
    for p in sorted(glob.glob(os.path.join(d, '*.ttf')) + glob.glob(os.path.join(d, '*.otf'))):
        cov = frozenset(chr(c) for c in TTFont(p, lazy=True).getBestCmap()) | {' '}
        f = ImageFont.truetype(p, 32)
        try:
            f.get_variation_axes(); out += [(p, w, cov) for w in (400, 550, 700)]
        except Exception:
            out.append((p, None, cov))
    return out


def render_line(text, font_spec, rng):
    p, wght, _ = font_spec; size = rng.randint(22, 56)
    font = ImageFont.truetype(p, size, layout_engine=ImageFont.Layout.RAQM)
    if wght: font.set_variation_by_axes([wght])
    stroke = 1 if rng.random() < 0.15 else 0                      # faux bold: thicker strokes and marks
    d = ImageDraw.Draw(Image.new('L', (8, 8)))
    l, t, r, b = d.textbbox((0, 0), text, font=font, direction='rtl', language='nqo', stroke_width=stroke)
    pad = int(size * rng.uniform(0.15, 0.5))
    bg = rng.randint(200, 255); fg = rng.randint(0, 70)
    im = Image.new('L', (r - l + 2 * pad, b - t + 2 * pad), bg)
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=font, fill=fg, direction='rtl', language='nqo',
                            stroke_width=stroke, stroke_fill=fg)
    return degrade(warp(im, bg, rng), rng)


def warp(im, bg, rng):
    """Geometry a single font never shows: horizontal stretch, slight rotation and shear, so the position of a mark
    relative to its letter varies the way it does across type designs."""
    if rng.random() < 0.6: im = im.resize((max(8, int(im.width * rng.uniform(0.8, 1.25))), im.height), Image.BILINEAR)
    if rng.random() < 0.4:
        sh = rng.uniform(-0.15, 0.15)
        im = im.transform((im.width + int(abs(sh) * im.height), im.height), Image.AFFINE,
                          (1, sh, -sh * im.height if sh > 0 else 0, 0, 1, 0), Image.BILINEAR, fillcolor=bg)
    if rng.random() < 0.4: im = im.rotate(rng.uniform(-1.5, 1.5), Image.BILINEAR, expand=True, fillcolor=bg)
    return im


def degrade(im, rng):
    """Mimic a screen recording: downscale (video resolution), blur, JPEG/H.264-like blocking, contrast jitter."""
    if rng.random() < 0.7:
        f = rng.uniform(0.35, 0.9); im = im.resize((max(8, int(im.width * f)), max(8, int(im.height * f))), Image.BILINEAR)
    if rng.random() < 0.5: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    if rng.random() < 0.7:
        buf = io.BytesIO(); im.save(buf, 'JPEG', quality=rng.randint(25, 90)); im = Image.open(io.BytesIO(buf.getvalue())).convert('L')
    return im


def to_input(im):
    """PIL L image -> float32 (H, W) in [0, 1], ink = 1, flipped so logical order runs left to right."""
    w = max(8, round(im.width * H / im.height)); im = im.resize((w, H), Image.BILINEAR).transpose(Image.FLIP_LEFT_RIGHT)
    a = 1.0 - np.asarray(im, dtype=np.float32) / 255.0
    return (a - a.min()) / max(1e-3, a.max() - a.min())


def cmd_render(a):
    rng = random.Random(a.seed); fonts = load_fonts(a.fonts); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in open(a.text, encoding='utf-8') if l.strip()]
    print(f'{len(fonts)} font variants, {len(lines)} source lines', flush=True)
    shard, k = [], 0
    for i in range(a.n):
        ws = rng.choice(lines).split(); n = rng.randint(2, 9); j = rng.randrange(max(1, len(ws) - n + 1))
        text = nfc(' '.join(ws[j:j + n]))
        ok = [f for f in fonts if set(text) <= f[2]]
        if not encode_text(text) or not ok: continue
        img = to_input(render_line(text, rng.choice(ok), rng))
        if img.shape[1] // 4 < 1.2 * len(encode_text(text)) + 2: continue  # CTC needs a frame per target
        shard.append(((img * 255).astype(np.uint8), text))
        if len(shard) == 20000 or i == a.n - 1:
            pickle.dump(shard, open(out / f'shard_{k:03d}.pkl', 'wb')); k += 1; shard = []
            print(f'{i + 1}/{a.n}', flush=True)


# ---- model ------------------------------------------------------------------------------------------------------
def build_model():
    import torch.nn as nn
    def blk(i, o, pool): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()] + ([nn.MaxPool2d(pool)] if pool else [])
    class CRNN(nn.Module):
        def __init__(s):
            super().__init__()
            s.cnn = nn.Sequential(*blk(1, 64, (2, 2)), *blk(64, 128, (2, 2)), *blk(128, 192, None), *blk(192, 192, (2, 1)),
                                  *blk(192, 256, None), *blk(256, 256, (5, 1)))              # H 40 -> 1, W -> W/4
            s.rnn = nn.LSTM(256, 256, 2, bidirectional=True, batch_first=True, dropout=0.2)
            s.out = nn.Linear(512, len(VOCAB) + 1)
        def forward(s, x):                                   # x: (B, 1, H, W)
            f = s.cnn(x).squeeze(2).transpose(1, 2)           # (B, W/4, C)
            return s.out(s.rnn(f)[0])                         # (B, T, V)
    return CRNN()


def batchify(items):
    import torch
    W = max(it[0].shape[1] for it in items); x = torch.zeros(len(items), 1, H, W)
    for i, (img, _) in enumerate(items): x[i, 0, :, :img.shape[1]] = torch.from_numpy(img.astype(np.float32) / 255.0)
    tg = [encode_text(t) for _, t in items]
    return x, torch.tensor([v for t in tg for v in t]), torch.tensor([len(t) for t in tg]), \
        torch.tensor([it[0].shape[1] // 4 for it in items])


def cer(pairs):
    def ed(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i]
            for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1]
    e = sum(ed(r, h) for r, h in pairs); n = sum(len(r) for r, _ in pairs)
    MARKS = set(chr(c) for c in range(0x07EB, 0x07F4))
    em = sum(ed([c for c in r if c in MARKS], [c for c in h if c in MARKS]) for r, h in pairs)
    nm = sum(sum(c in MARKS for c in r) for r, _ in pairs)
    base = lambda s: ''.join(c for c in s if c not in MARKS)
    eb = sum(ed(base(r), base(h)) for r, h in pairs); nb = sum(len(base(r)) for r, _ in pairs)
    return {'cer': round(100 * e / max(n, 1), 2), 'mark_seq_er': round(100 * em / max(nm, 1), 2),
            'base_cer': round(100 * eb / max(nb, 1), 2), 'lines': len(pairs)}


def greedy(model, imgs, dev, conf=False):
    """Greedy CTC reading of each image. conf=True also returns, per image, the mean top probability over the frames
    that emit a character (1.0 for an empty reading): low values flag non-N'Ko text such as Arabic or Latin."""
    import torch
    model.eval(); out, cs = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            x, _, _, _ = batchify([(im, 'ߊ') for im in imgs[i:i + 32]])
            pr = model(x.to(dev)).softmax(-1).cpu(); pm, lg = pr.max(-1)
            for k, im in enumerate(imgs[i:i + 32]):
                n = im.shape[1] // 4; ids = lg[k][:n].tolist(); out.append(nfc(decode_ids(ids)))
                emit = [pm[k][t].item() for t in range(n) if ids[t] != 0]
                cs.append(round(sum(emit) / len(emit), 4) if emit else 1.0)
    model.train(); return (out, cs) if conf else out


def cmd_train(a):
    import torch, torch.nn as nn
    torch.manual_seed(0); random.seed(0); torch.set_num_threads(int(os.environ.get('THREADS', '4')))
    dev = torch.device(os.environ.get('DEVICE', 'cpu'))
    data = [it for p in sorted(Path(a.synth).glob('*.pkl')) for it in pickle.load(open(p, 'rb'))]
    random.shuffle(data); held = data[:1000]; data = data[1000:]
    data.sort(key=lambda it: it[0].shape[1]); bs = 32
    batches = [data[i:i + bs] for i in range(0, len(data), bs)]
    model = build_model().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.05)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True); t0 = time.time(); best = 1e9
    print(f'{len(data)} train lines, {len(held)} held out, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params', flush=True)
    for step in range(1, a.steps + 1):
        x, y, yl, xl = batchify(random.choice(batches))
        lp = model(x.to(dev)).log_softmax(-1).transpose(0, 1)
        loss = ctc(lp.cpu(), y, xl, yl)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        if step % 200 == 0: print(f'step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)', flush=True)
        if step % 2000 == 0 or step == a.steps:
            hyp = greedy(model, [im for im, _ in held], dev); m = cer(list(zip([t for _, t in held], hyp)))
            print(f'step {step} held-out synthetic {m}', flush=True)
            if m['cer'] < best:
                best = m['cer']; torch.save({'state': model.state_dict(), 'vocab': VOCAB, 'H': H, 'step': step, 'held': m}, a.out)


def load(ckpt):
    import torch
    ck = torch.load(ckpt, map_location='cpu'); m = build_model(); m.load_state_dict(ck['state']); return m


def cmd_eval(a):
    m = load(a.ckpt); pairs = []
    for g in sorted(glob.glob(os.path.join(a.gt_dir, '*.gt.txt'))):
        ref = nfc(open(g, encoding='utf-8').read().strip()); nonsp = [c for c in ref if not c.isspace()]
        if not nonsp or sum('\u07C0' <= c <= '\u07FF' for c in nonsp) < 0.9 * len(nonsp): continue   # N'Ko lines only
        pairs.append((ref, to_input(Image.open(g.replace('.gt.txt', '.png')).convert('L'))))
    hyp = greedy(m, [(p[1] * 255).astype(np.uint8) for p in pairs], 'cpu')
    res = cer([(r, h) for (r, _), h in zip(pairs, hyp)]); print(json.dumps(res))
    if a.out: json.dump({'metrics': res, 'samples': [{'ref': r, 'hyp': h} for (r, _), h in list(zip(pairs, hyp))[:50]]},
                        open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


# ---- slides -----------------------------------------------------------------------------------------------------
def find_lines(gray, x0, x1, y0, y1):
    """Text line boxes in a page region by horizontal projection; tone marks above a line join it (dilated rows)."""
    a = 255 - np.asarray(gray, dtype=np.int16)[y0:y1, x0:x1]
    ink = (a > 90).sum(1); on = ink > max(3, 0.004 * (x1 - x0))
    on = np.convolve(on.astype(int), np.ones(5, int), 'same') > 0          # close gaps of up to 4 px (marks, dots)
    runs, start = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and start is None: start = y
        if not v and start is not None:
            if y - start >= 12: runs.append((start, y))
            start = None
    if not runs: return []
    med = float(np.median([e - s for s, e in runs]))
    rowink = (a > 90).sum(1)
    def split(s, e):                                   # a run taller than 1.6 line heights holds several lines
        if e - s <= 1.6 * med: return [(s, e)]
        k = max(1, round((e - s) / med)); cuts = [s]
        for i in range(1, k):
            c = s + round(i * (e - s) / k); lo, hi = c - int(0.3 * med), c + int(0.3 * med)
            cuts.append(lo + int(np.argmin(rowink[lo:hi])))
        cuts.append(e); return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
    boxes = []
    for s, e in runs:
        for s2, e2 in split(s, e):
            cols = np.where((a[s2:e2] > 90).any(0))[0]
            if not len(cols): continue
            w = cols[-1] - cols[0]
            if w < 0.15 * (x1 - x0) or not (0.6 * med <= e2 - s2 <= 1.6 * med): continue   # not a text line
            boxes.append((x0 + cols[0] - 4, y0 + s2 - 2, x0 + cols[-1] + 5, y0 + e2 + 2))
    return boxes


def cmd_frames(a):
    """OCR every text line on lesson frames. --frames takes files or directories (searched recursively for .png; the
    frame is recorded as its path relative to the directory, e.g. <video_id>/f_0001.png). --region x0,y0,x1,y1 or
    'auto' (whole frame: lesson layouts vary, so non-N'Ko lines are kept and flagged by their confidence instead)."""
    m = load(a.ckpt); lex = set(l.strip() for l in open(a.lexicon, encoding='utf-8')) if a.lexicon else set()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import tone_tier as T
    frames = []
    for f in a.frames:
        if os.path.isdir(f): frames += [(p, os.path.relpath(p, f)) for p in sorted(glob.glob(os.path.join(f, '**', '*.png'), recursive=True))]
        else: frames.append((f, os.path.basename(f)))
    out = open(a.out, 'w', encoding='utf-8'); tot = hit = 0
    for f, name in frames:
        g = Image.open(f).convert('L')
        x0, y0, x1, y1 = (0, 0, g.width, g.height) if a.region == 'auto' else [int(v) for v in a.region.split(',')]
        boxes = find_lines(g, x0, x1, y0, y1); crops = [to_input(g.crop(b)) for b in boxes]
        hyps, cs = greedy(m, [(c * 255).astype(np.uint8) for c in crops], 'cpu', conf=True) if crops else ([], [])
        for b, h, c in zip(boxes, hyps, cs):
            ws = [w for w in h.split() if any(ch in T.TBU for ch in w)]
            hw = sum(T.written_norm(w) in lex for w in ws); tot += len(ws); hit += hw
            out.write(json.dumps({'frame': name, 'box': [int(v) for v in b], 'text': h, 'conf': c,
                                  'words': len(ws), 'lexicon_hits': hw}, ensure_ascii=False) + '\n')
    print(json.dumps({'frames': len(frames), 'words': tot, 'lexicon_hit_pct': round(100 * hit / max(tot, 1), 2)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    x = s.add_parser('render'); x.add_argument('--text'); x.add_argument('--fonts'); x.add_argument('--n', type=int, default=200000)
    x.add_argument('--out'); x.add_argument('--seed', type=int, default=0)
    x = s.add_parser('train'); x.add_argument('--synth'); x.add_argument('--out'); x.add_argument('--steps', type=int, default=30000)
    x = s.add_parser('eval'); x.add_argument('--ckpt'); x.add_argument('--gt-dir'); x.add_argument('--out')
    x = s.add_parser('frames'); x.add_argument('--ckpt'); x.add_argument('--frames', nargs='+'); x.add_argument('--lexicon')
    x.add_argument('--region', default='300,165,1000,680'); x.add_argument('--out')
    a = p.parse_args(); {'render': cmd_render, 'train': cmd_train, 'eval': cmd_eval, 'frames': cmd_frames}[a.cmd](a)
