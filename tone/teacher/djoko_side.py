#!/usr/bin/env python3
"""Pool transcribe.py --metrics output of one directory into the PREREG-djoko measures (round 7 uses it per arm)."""
import glob, json, sys
seg = [json.loads(l) for p in glob.glob(f'{sys.argv[1]}/*.jsonl') for l in open(p, encoding='utf-8')]
seg = [s for s in seg if s['end_s'] - s['start_s'] >= 1.0 and len(s['words']) >= 2]
nw = sum(len(s['words']) for s in seg); mins = sum(s['end_s'] - s['start_s'] for s in seg) / 60
pn = sum(s.get('pitch_n', 0) for s in seg); pa = sum(s.get('pitch_agree', 0) for s in seg)
ce = sum(s.get('cons_err', 0) for s in seg); cl = sum(s.get('cons_len', 0) for s in seg)
print(json.dumps({'dir': sys.argv[1], 'segments': len(seg), 'words': nw, 'words_per_min': round(nw / max(mins, 1e-9), 1),
                  'pitch_agreement': round(pa / max(1, pn), 4), 'pitch_vowels': pn, 'letter_consistency_cer': round(ce / max(1, cl), 4),
                  'lexicon_rate': round(sum(x['in_lexicon'] for s in seg for x in s['words']) / max(1, nw), 4),
                  'low_conf_tone_share': round(sum(x['tone_conf'] < 0.6 for s in seg for x in s['words']) / max(1, nw), 4)}))
