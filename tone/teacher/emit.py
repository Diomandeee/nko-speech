#!/usr/bin/env python3
"""Teacher line, step 2: per-frame CTC log-probs of T1 over whole Baba lessons (docs/PROGRAM.md line 1).

T1 = the w2v-BERT 2.0 Bambara Latin CTC model (Mac4 ~/Developer/nko-encoder-pilot/run_T1/final.pt, benchmark CER
18.22 with a word LM). Its output frame is 40 ms (2x stacked 10 ms features, adapter stride 2). A lesson is cut into
PIECE-second pieces with HOP-second steps; each piece keeps only its middle, so every 40 ms frame comes from a piece
that saw at least (PIECE - HOP) / 2 seconds of context on both sides. Output per lesson: <out>/<id>.npz with
lp = float16 log_softmax [T, V+1] (blank 0, char i = vocab[i-1]), vocab, frame_s = 0.04, audio sha256.

  emit.py --ckpt final.pt --audio baba/audio --out emissions [--ids id ... | --ids-file f] [--device cuda] [--batch 16]
Workers sharing one --out directory skip a lesson whose <id>.npz.part.npz exists (it is written at the end only).
"""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np

SR, FRAME_S, PIECE, HOP = 16000, 0.04, 24.0, 16.0


def load_model(path, device):
    import torch, torch.nn as nn
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertModel
    ck = torch.load(path, map_location='cpu'); heads, vocab = ck['heads'], ck['vocab']
    cfg = Wav2Vec2BertConfig.from_pretrained('facebook/w2v-bert-2.0', layerdrop=0.0, add_adapter=True,
                                             adapter_stride=2, num_adapter_layers=1)

    class M(nn.Module):  # same module names as train_w2vbert.build, so the state dict loads unchanged
        def __init__(s):
            super().__init__()
            s.enc = Wav2Vec2BertModel(cfg); s.drop = nn.Dropout(0.1)
            s.heads = nn.ModuleDict({k: nn.Linear(cfg.output_hidden_size, len(vocab[k]) + 1) for k in heads})

        def forward(s, feats, mask):
            return s.heads['latin'](s.enc(input_features=feats, attention_mask=mask).last_hidden_state)

    m = M(); m.load_state_dict({k: v.float() for k, v in ck['state'].items()})
    dt = torch.float16 if device == 'cuda' else torch.float32
    return m.to(device=device, dtype=dt).eval(), vocab['latin'], dt


def read16(path):
    raw = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def emit(model, fe, dt, device, w, batch):
    import torch
    n_frames = int(np.ceil(len(w) / SR / FRAME_S)); out = np.zeros((n_frames, model.heads['latin'].out_features), np.float16)
    starts = np.arange(0, max(len(w) / SR - (PIECE - HOP), 1e-9), HOP)
    margin = (PIECE - HOP) / 2
    for b in range(0, len(starts), batch):
        ss = starts[b:b + batch]
        pieces = [w[int(s * SR):int((s + PIECE) * SR)] for s in ss]
        x = fe(pieces, sampling_rate=SR, return_tensors='pt', return_attention_mask=True, padding=True)
        with torch.no_grad():
            lp = model(x['input_features'].to(device, dt), x['attention_mask'].to(device)).float().log_softmax(-1).cpu().numpy()
        for s, p, l in zip(ss, pieces, lp):
            keep_from = 0.0 if s == 0 else margin
            keep_to = PIECE if s + PIECE >= len(w) / SR else PIECE - margin
            f0, f1 = int(round(keep_from / FRAME_S)), int(round(min(keep_to, len(p) / SR) / FRAME_S))
            g0 = int(round(s / FRAME_S)) + f0
            n = min(f1 - f0, len(l) - f0, n_frames - g0)
            if n > 0: out[g0:g0 + n] = l[f0:f0 + n]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True); p.add_argument('--audio', required=True); p.add_argument('--out', required=True)
    p.add_argument('--ids', nargs='*'); p.add_argument('--ids-file', help='one id per line, in this order'); p.add_argument('--device', default='cpu'); p.add_argument('--batch', type=int, default=8)
    p.add_argument('--limit-s', type=float, help='only the first N seconds (smoke test)')
    a = p.parse_args()
    from transformers import SeamlessM4TFeatureExtractor
    model, vocab, dt = load_model(a.ckpt, a.device)
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    os.makedirs(a.out, exist_ok=True)
    ids = a.ids or ([l.strip() for l in open(a.ids_file) if l.strip()] if a.ids_file else
                    sorted(f[:-4] for f in os.listdir(a.audio) if f.endswith('.mka')))
    ckpt_sha = hashlib.sha256(open(a.ckpt, 'rb').read()).hexdigest()
    for i in ids:
        dst = f'{a.out}/{i}.npz'
        if (os.path.exists(dst) or os.path.exists(dst + '.part.npz')) and not a.limit_s: continue  # done, or another worker on this disk is writing it
        t0 = time.time(); src = f'{a.audio}/{i}.mka'
        w = read16(src)
        if a.limit_s: w = w[:int(a.limit_s * SR)]
        lp = emit(model, fe, dt, a.device, w, a.batch)
        np.savez(dst + '.part.npz', lp=lp, vocab=np.array(vocab), frame_s=FRAME_S,
                 audio_sha256=hashlib.sha256(open(src, 'rb').read()).hexdigest(), ckpt_sha256=ckpt_sha)
        os.replace(dst + '.part.npz', dst)
        nb = float((lp.argmax(-1) != 0).mean())
        print(json.dumps({'id': i, 'audio_s': round(len(w) / SR, 1), 'frames': len(lp), 'non_blank': round(nb, 3),
                          'rtf': round((time.time() - t0) / (len(w) / SR), 4)}), flush=True)


if __name__ == '__main__':
    main()
