#!/usr/bin/env python3
"""Phase 6b (PREREG-r6b.md): decode unlabelled lessons with the round-5 model, cut segments at pauses, keep those that
pass the lexicon, pitch and confidence filters, and write them as phrase-like training units (index.jsonl + clips).

  selftrain_decode.py --ckpt tone_r5_E.pt --audio audio --lessons r6b_subset_lessons.txt --lexicon written_lexicon.txt --out pseudo
Output: <out>/clips/<id>.flac, <out>/index.jsonl (round p6, vowels with spans, cls), <out>/stats.json, <out>/segments_all.jsonl
"""
import argparse, collections, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import tone_tier as T
from train_toned import SR, to16k
from train_tone import FRAME, MARKS, CLS_OF, load_tone_model, greedy_path, spans_from_chars, tone_logits, pool, NF0, mark_for
import pitch_evidence as PE

WIN, HOP, EDGE = 20.0, 18.0, 1.0           # 20 s windows, keep the middle 18 s (1 s trimmed each side), hop 18 s
GAP_FRAMES, MIN_S, MAX_S, MIN_WORDS = 6, 2.0, 12.0, 3
LEX_MIN, PITCH_MIN, PITCH_N, CONF_V, CONF_L = 0.80, 0.65, 4, 0.80, 0.70


def split_segments(ids, keep0, keep1, gap=GAP_FRAMES):
    """Frame argmax ids (0 = blank) -> [(f0, f1)] runs of speech separated by >= gap blank frames, within [keep0, keep1)."""
    segs, f = [], keep0
    while f < keep1:
        while f < keep1 and ids[f] == 0: f += 1
        if f >= keep1: break
        g = f
        while g < keep1:
            if ids[g] == 0:
                h = g
                while h < keep1 and ids[h] == 0: h += 1
                if h - g >= gap or h >= keep1: break
                g = h
            else: g += 1
        segs.append((f, g)); f = g
    return segs


def decode(path):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32767


def main():
    import torch, soundfile as sf
    from transformers import SeamlessM4TFeatureExtractor
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt'); ap.add_argument('--audio'); ap.add_argument('--lessons'); ap.add_argument('--lexicon'); ap.add_argument('--out'); ap.add_argument('--filters', default='lex,pitch,conf')
    a = ap.parse_args(); os.makedirs(f'{a.out}/clips', exist_ok=True)
    model, ck, _ = load_tone_model(a.ckpt); model = model.cuda().eval(); vocab = ck['vocab']['nko']
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    lex = {''.join(c for c in T.written_norm(l.strip()) if c not in MARKS) for l in open(a.lexicon, encoding='utf-8') if l.strip()}
    lessons = [l.strip() for l in open(a.lessons) if l.strip()]
    stats = collections.Counter(); kept = []; allseg = open(f'{a.out}/segments_all.jsonl', 'w', encoding='utf-8'); idx = open(f'{a.out}/index.jsonl', 'w', encoding='utf-8')
    for li, les in enumerate(lessons):
        src = next((f'{a.audio}/{les}{e}' for e in ('.mka', '.opus', '.m4a', '.webm', '.wav') if os.path.exists(f'{a.audio}/{les}{e}')), None)
        if not src: stats['no_audio'] += 1; print(f'NO_AUDIO {les}', flush=True); continue
        w = decode(src); dur = len(w) / SR; stats['hours_decoded'] += dur / 3600
        # 1) windows -> per-frame argmax ids, max-prob, and encoder features kept per window for span pooling
        starts = np.arange(0, max(dur - EDGE, 0.01), HOP)
        for s0 in starts:
            a0 = max(0.0, s0 - EDGE); a1 = min(dur, s0 + WIN - EDGE); seg = w[int(a0 * SR):int(a1 * SR)]
            if len(seg) < SR: continue
            x = fe([seg], sampling_rate=SR, return_tensors='pt', return_attention_mask=True)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = model['base'].enc(input_features=x['input_features'].cuda(), attention_mask=x['attention_mask'].cuda()).last_hidden_state
                lg = model['base'].heads['nko'](o)[0].float()
            prob = lg.softmax(-1); ids = prob.argmax(-1).cpu().numpy(); pmax = prob.max(-1).values.cpu().numpy(); Tn = len(ids)
            keep0, keep1 = int(round((s0 - a0) / FRAME)) if a0 < s0 else 0, Tn - (int(round(EDGE / FRAME)) if a1 < dur else 0)
            segs = split_segments(ids, keep0, keep1)  # 2) segments between pauses, inside the kept frame range
            for (f0, f1) in segs:
                sec = (f1 - f0) * FRAME
                if not (MIN_S <= sec <= MAX_S): stats['len_reject'] += 1; continue
                path = [(vocab[t - 1], fr - f0) for fr, t in enumerate(ids[f0:f1], start=f0) if t != 0 and (fr == f0 or ids[fr - 1] != t)]
                text, segstr, spans = spans_from_chars(path, f1 - f0)
                words = text.split()
                if len(words) < MIN_WORDS: stats['few_words'] += 1; continue
                # (a) lexicon
                lexhit = np.mean([''.join(c for c in wd if c not in MARKS) in lex for wd in words])
                # classifier marks + confidence on own spans
                vows = [(0, f0 + s[0], f0 + s[1], 0, np.zeros(NF0, np.float32)) for s in spans if s]
                if vows:
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): pr = tone_logits(model, o, vows, 'cuda').float().softmax(-1)
                    pc, pv = pr.argmax(-1).tolist(), pr.max(-1).values.tolist()
                else: pc, pv = [], []
                cls, conf, k = [], [], 0
                for s in spans:
                    if s is None: cls.append(3); conf.append(1.0)
                    else: cls.append(pc[k]); conf.append(pv[k]); k += 1
                conf_v = float(np.mean(conf)) if conf else 0.0; conf_l = float(pmax[f0:f1].mean())
                # (b) pitch agreement over the segment
                t0s, t1s = a0 + f0 * FRAME, a0 + f1 * FRAME; aud = w[int(t0s * SR):int(t1s * SR)]
                tt, ff = PE.f0_track(aud, SR); st = PE.normalize_f0(tt, ff); agree = n_hl = 0
                if st is not None:
                    for s, c in zip(spans, cls):
                        if s is None or c not in (1, 2): continue
                        m = (tt >= s[0] * FRAME) & (tt < s[1] * FRAME) & ~np.isnan(st)
                        if m.sum() < 2: continue
                        n_hl += 1; agree += (st[m].mean() > 0) == (c == 1)
                pitch_ok = n_hl >= PITCH_N and agree / n_hl >= PITCH_MIN
                row = {'lesson': les, 'start_s': round(t0s, 2), 'end_s': round(t1s, 2), 'text': text, 'n_words': len(words), 'lex': round(float(lexhit), 3),
                       'pitch_n': n_hl, 'pitch_agree': round(agree / n_hl, 3) if n_hl else None, 'conf_v': round(conf_v, 3), 'conf_l': round(conf_l, 3)}
                ok = {'lex': lexhit >= LEX_MIN, 'pitch': pitch_ok, 'conf': conf_v >= CONF_V and conf_l >= CONF_L}
                for kk, v in ok.items(): stats[f'pass_{kk}'] += v
                stats['candidates'] += 1; row['keep'] = all(ok[k] for k in a.filters.split(','))  # PREREG-r7: pitch can be left out; allseg.write(json.dumps(row, ensure_ascii=False) + '\n')
                if not row['keep']: continue
                cid = f'p6_{les}_{len(kept):05d}'; sf.write(f'{a.out}/clips/{cid}.flac', aud, SR)
                # compose the toned transcript word by word from the segment string and the predicted classes
                outw, k2 = [], 0
                for wd in segstr.split():
                    longs = [u[2] for u in T.seg_units(wd) if u[0] in T.TBU]; labs = [mark_for(c, l) for c, l in zip(cls[k2:k2 + len(longs)], longs)]; k2 += len(longs)
                    try: outw.append(T.compose(wd, labs))
                    except Exception: outw.append(wd)
                toned = ' '.join(outw)
                kept.append(cid); stats['kept_hours'] += sec / 3600
                idx.write(json.dumps({'id': cid, 'lesson': les, 'heldout': False, 'round': 'p6', 'dur': round(sec, 3), 'nko': toned, 'latin': '', 'seg': segstr,
                                      'tones': [mark_for(c, False) for c in cls], 'cls': cls, 'marked': any(c in (1, 2) for c in cls), 'lesson_s': round(t0s, 3),
                                      'n_words': len(words), 'conf_v': round(conf_v, 3), 'conf_l': round(conf_l, 3), 'pitch_agree': row['pitch_agree'],
                                      'vowels': [({'start': round(s[0] * FRAME, 3), 'end': round(s[1] * FRAME, 3), 'tbu': None, 'f0_mean': None} if s else
                                                  {'start': None, 'end': None, 'tbu': None, 'f0_mean': None}) for s in spans]}, ensure_ascii=False) + '\n')
        if (li + 1) % 10 == 0: print(f'{li + 1}/{len(lessons)} lessons, candidates {stats["candidates"]}, kept {len(kept)} ({stats["kept_hours"]:.2f} h)', flush=True)
    allseg.close(); idx.close()
    out = {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v)) for k, v in stats.items()}; out['kept'] = len(kept)
    for kk in ('lex', 'pitch', 'conf'): out[f'rate_{kk}'] = round(stats[f'pass_{kk}'] / max(1, stats['candidates']), 4)
    out['rate_all'] = round(len(kept) / max(1, stats['candidates']), 4)
    json.dump(out, open(f'{a.out}/stats.json', 'w'), indent=1); print('DECODE_DONE ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
