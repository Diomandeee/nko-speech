#!/usr/bin/env python3
"""Round 9 step 1 (PREREG-r9.md): letter-only N'Ko emissions of a round-3+ model for whole lessons. 20 s windows,
middle 18 s kept; tone-mark classes merged into blank so a search sees letters only. Output per lesson in the T1
emissions format: <out>/<id>.npz with lp (T, V+1) float16 log-probs, vocab (V,), frame_s, audio path.

  emit_nko.py --ckpt tone_r8_I.pt --audio audio --lessons ids.txt --out emis_nko
"""
import argparse, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from train_toned import SR
from train_tone import FRAME, MARKS, load_tone_model
from selftrain_decode import WIN, HOP, EDGE, decode


def main():
    import torch
    from transformers import SeamlessM4TFeatureExtractor
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt'); ap.add_argument('--audio'); ap.add_argument('--lessons'); ap.add_argument('--out'); ap.add_argument('--device', default='cuda')
    a = ap.parse_args(); dev = a.device; os.makedirs(a.out, exist_ok=True)
    model, ck, _ = load_tone_model(a.ckpt); model = model.to(dev).eval(); vocab = ck['vocab']['nko']
    keep = [i for i, c in enumerate(vocab) if c not in MARKS]; merge = [i for i, c in enumerate(vocab) if c in MARKS]
    out_vocab = [vocab[i] for i in keep]
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    ids = [l.strip() for l in open(a.lessons) if l.strip()]
    for n, les in enumerate(ids):
        dst = f'{a.out}/{les}.npz'
        if os.path.exists(dst): continue
        src = next((f'{a.audio}/{les}{e}' for e in ('.mka', '.opus', '.webm', '.m4a', '.wav') if os.path.exists(f'{a.audio}/{les}{e}')), None)
        if not src: print(f'NO_AUDIO {les}', flush=True); continue
        w = decode(src); dur = len(w) / SR; T = int(np.ceil(dur / FRAME)); lp = np.full((T, len(keep) + 1), -30.0, np.float32); lp[:, 0] = 0.0
        for s0 in np.arange(0, max(dur - EDGE, 0.01), HOP):
            a0 = max(0.0, s0 - EDGE); a1 = min(dur, s0 + WIN - EDGE); seg = w[int(a0 * SR):int(a1 * SR)]
            if len(seg) < SR // 4: continue
            x = fe([seg], sampling_rate=SR, return_tensors='pt', return_attention_mask=True)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16 if dev != 'mps' else torch.float16):
                o = model['base'].enc(input_features=x['input_features'].to(dev), attention_mask=x['attention_mask'].to(dev)).last_hidden_state
                p = model['base'].heads['nko'](o)[0].float().softmax(-1)
            blank = p[:, 0] + (p[:, [m + 1 for m in merge]].sum(-1) if merge else 0)
            q = torch.cat([blank[:, None], p[:, [k + 1 for k in keep]]], -1).clamp_min(1e-9).log().cpu().numpy()
            f0 = int(round(a0 / FRAME)); k0 = int(round((s0 - a0) / FRAME)) if a0 < s0 else 0
            k1 = q.shape[0] - (int(round(EDGE / FRAME)) if a1 < dur else 0)
            t0, t1 = f0 + k0, min(T, f0 + k1)
            if t1 > t0: lp[t0:t1] = q[k0:k0 + (t1 - t0)]
        np.savez(dst, lp=lp.astype(np.float16), vocab=np.array(out_vocab), frame_s=np.array(FRAME), audio=np.array(src))
        if (n + 1) % 20 == 0: print(f'{n + 1}/{len(ids)} lessons emitted', flush=True)
    print('EMIT_DONE', flush=True)


if __name__ == '__main__':
    main()
