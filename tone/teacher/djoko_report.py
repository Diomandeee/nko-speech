#!/usr/bin/env python3
"""Pool the per-segment metrics of transcribe.py --metrics 1 into the PREREG-djoko measures, per side."""
import json, sys, glob, os
def side(paths):
    seg = [json.loads(l) for p in paths for l in open(p, encoding='utf-8')]; seg = [s for s in seg if s['end_s'] - s['start_s'] >= 1.0 and len(s['words']) >= 2]
    nw = sum(len(s['words']) for s in seg); mins = sum(s['end_s'] - s['start_s'] for s in seg) / 60
    pn = sum(s.get('pitch_n', 0) for s in seg); pa = sum(s.get('pitch_agree', 0) for s in seg)
    ce = sum(s.get('cons_err', 0) for s in seg); cl = sum(s.get('cons_len', 0) for s in seg)
    return {'files': len(paths), 'segments': len(seg), 'words': nw, 'speech_min': round(mins, 1), 'words_per_min': round(nw / max(mins, 1e-9), 1),
            'pitch_agreement': round(pa / max(1, pn), 4), 'pitch_vowels': pn, 'letter_consistency_cer': round(ce / max(1, cl), 4),
            'lexicon_rate': round(sum(x['in_lexicon'] for s in seg for x in s['words']) / max(1, nw), 4),
            'low_conf_tone_share': round(sum(x['tone_conf'] < 0.6 for s in seg for x in s['words']) / max(1, nw), 4)}
baba = [f'{sys.argv[1]}/{i}.jsonl' for i in ('7eUCBnvtnS4', 'ImxgjPySh7k', 'lPTLJBmgjZA')]
djoko = [p for p in glob.glob(f'{sys.argv[1]}/*.jsonl') if p not in baba]
r = {'baba': side(baba), 'djoko': side(djoko)}; b, d = r['baba'], r['djoko']
r['tone_carries_over'] = d['pitch_agreement'] >= b['pitch_agreement'] - 0.05 and d['pitch_agreement'] > 0.55
r['letters_carry_over'] = d['letter_consistency_cer'] <= b['letter_consistency_cer'] + 0.10 and d['lexicon_rate'] >= b['lexicon_rate'] - 0.10
print(json.dumps(r, indent=1)); json.dump(r, open(f'{sys.argv[1]}/djoko_report.json', 'w'), indent=1)
