#!/usr/bin/env python3
"""Phase 7: whole-lesson transcription with the reference model (round 5 E), greedy letters + classifier marks, the
reference decoder. 20 s windows (middle 18 s kept), segments split at pauses (>= 240 ms of blanks). Per segment: time,
toned N'Ko, Latin reading from the same model's latin head, per-word lexicon flag, per-vowel tone confidence.

  transcribe.py --ckpt tone_r5_E.pt --audio audio --lessons lessons.txt --lexicon written_lexicon.txt --out transcripts
Output: <out>/<lesson>.jsonl (one row per segment) and <out>/<lesson>.txt (readable: [mm:ss] text, ? = word not in
lexicon, a vowel's tone marked low-confidence (< 0.6) is followed by ˀ).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
import tone_tier as T
from train_toned import SR, norm, greedy
from train_tone import FRAME, MARKS, NF0, load_tone_model, spans_from_chars, tone_logits, mark_for
from selftrain_decode import WIN, HOP, EDGE, decode, split_segments
import pitch_evidence as PE
sys.path.insert(0, os.path.join(HERE, '..', '..', 'labels'))
import latin_to_nko as L2N
from train_toned import edit

LOW_CONF = 0.6


def compose_words(segstr, cls, conf):
    """Segment string + per-TBU classes/confidences -> [(toned word, min tone confidence over its vowels)]."""
    out, k = [], 0
    for wd in segstr.split():
        longs = [u[2] for u in T.seg_units(wd) if u[0] in T.TBU]; n = len(longs)
        labs = [mark_for(c, l) for c, l in zip(cls[k:k + n], longs)]; cf = conf[k:k + n]; k += n
        try: w = T.compose(wd, labs)
        except Exception: w = wd
        out.append((w, min(cf) if cf else 1.0))
    return out


def main():
    import torch
    from transformers import SeamlessM4TFeatureExtractor
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt'); ap.add_argument('--audio'); ap.add_argument('--lessons'); ap.add_argument('--lexicon'); ap.add_argument('--out'); ap.add_argument('--metrics', type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    model, ck, _ = load_tone_model(a.ckpt); model = model.cuda().eval(); vocab = ck['vocab']
    fe = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')
    lex = {''.join(c for c in T.written_norm(l.strip()) if c not in MARKS) for l in open(a.lexicon, encoding='utf-8') if l.strip()}
    for les in [l.strip() for l in open(a.lessons) if l.strip()]:
        src = next((f'{a.audio}/{les}{e}' for e in ('.mka', '.opus', '.webm', '.m4a', '.wav') if os.path.exists(f'{a.audio}/{les}{e}')), None)
        if not src: print(f'MISSING {les}', flush=True); continue
        w = decode(src); dur = len(w) / SR; rows = []
        for s0 in np.arange(0, max(dur - EDGE, 0.01), HOP):
            a0 = max(0.0, s0 - EDGE); a1 = min(dur, s0 + WIN - EDGE); seg = w[int(a0 * SR):int(a1 * SR)]
            if len(seg) < SR // 2: continue
            x = fe([seg], sampling_rate=SR, return_tensors='pt', return_attention_mask=True)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = model['base'].enc(input_features=x['input_features'].cuda(), attention_mask=x['attention_mask'].cuda()).last_hidden_state
                lg = {k: hd(o)[0].float() for k, hd in model['base'].heads.items()}
            ids = lg['nko'].argmax(-1).cpu().numpy(); Tn = len(ids)
            keep0 = int(round((s0 - a0) / FRAME)) if a0 < s0 else 0; keep1 = Tn - (int(round(EDGE / FRAME)) if a1 < dur else 0)
            for f0, f1 in split_segments(ids, keep0, keep1):
                path = [(vocab['nko'][t - 1], fr - f0) for fr, t in enumerate(ids[f0:f1], start=f0) if t != 0 and (fr == f0 or ids[fr - 1] != t)]
                text, segstr, spans = spans_from_chars(path, f1 - f0)
                if not text.strip(): continue
                vows = [(0, f0 + s[0], f0 + s[1], 0, np.zeros(NF0, np.float32)) for s in spans if s]
                pc, pv = [], []
                if vows:
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): pr = tone_logits(model, o, vows, 'cuda').float().softmax(-1)
                    pc, pv = pr.argmax(-1).tolist(), pr.max(-1).values.tolist()
                cls, conf, k = [], [], 0
                for s in spans:
                    if s is None: cls.append(3); conf.append(1.0)
                    else: cls.append(pc[k]); conf.append(pv[k]); k += 1
                words = compose_words(segstr, cls, conf)
                latin = norm(greedy(lg['latin'][f0:f1], vocab['latin']))
                m = {}
                if a.metrics:  # PREREG-djoko: pitch agreement of high/low marks, nko-vs-latin letter consistency
                    t0s = a0 + f0 * FRAME; aud = w[int(t0s * SR):int((a0 + f1 * FRAME) * SR)]; agree = nhl = 0
                    if len(aud) > SR // 2:
                        tt, ff = PE.f0_track(aud, SR); st = PE.normalize_f0(tt, ff)
                        if st is not None:
                            for sp, c in zip(spans, cls):
                                if sp is None or c not in (1, 2): continue
                                mk = (tt >= sp[0] * FRAME) & (tt < sp[1] * FRAME) & ~np.isnan(st)
                                if mk.sum() < 2: continue
                                nhl += 1; agree += int(bool(st[mk].mean() > 0) == (c == 1))
                    la_nko = ''.join(T.decompose(T.nfc(L2N.word_to_nko(x)))[0] for x in latin.split() if x)
                    nk = ''.join(T.decompose(wd)[0] for wd in segstr.split())
                    m = {'pitch_n': int(nhl), 'pitch_agree': int(agree), 'cons_err': int(edit(nk, la_nko)), 'cons_len': int(max(1, len(nk)))}
                rows.append({'start_s': round(a0 + f0 * FRAME, 2), 'end_s': round(a0 + f1 * FRAME, 2), 'nko': ' '.join(wd for wd, _ in words), 'latin': latin, **m,
                             'words': [{'w': wd, 'in_lexicon': ''.join(c for c in wd if c not in MARKS) in lex, 'tone_conf': round(cf, 3)} for wd, cf in words]})
        with open(f'{a.out}/{les}.jsonl', 'w', encoding='utf-8') as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        nw = sum(len(r['words']) for r in rows); inlex = sum(x['in_lexicon'] for r in rows for x in r['words']); low = sum(x['tone_conf'] < LOW_CONF for r in rows for x in r['words'])
        with open(f'{a.out}/{les}.txt', 'w', encoding='utf-8') as f:
            f.write(f'# {les}  ({dur / 60:.1f} min, {len(rows)} segments, {nw} words; {inlex / max(1, nw):.0%} in lexicon; {low / max(1, nw):.0%} words with a low-confidence tone)\n')
            f.write('# ? = word not in the written lexicon   ˀ = tone mark with confidence < 0.6\n\n')
            for r in rows:
                m, s = divmod(int(r['start_s']), 60)
                ws = ' '.join(x['w'] + ('ˀ' if x['tone_conf'] < LOW_CONF else '') + ('' if x['in_lexicon'] else '?') for x in r['words'])
                f.write(f'[{m:02d}:{s:02d}] {ws}\n         {r["latin"]}\n')
        print(f'TRANSCRIBED {les}: {dur / 60:.1f} min, {len(rows)} segments, {nw} words, in-lexicon {inlex / max(1, nw):.3f}, low-tone-conf {low / max(1, nw):.3f}', flush=True)


if __name__ == '__main__':
    main()
