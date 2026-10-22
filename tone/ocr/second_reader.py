#!/usr/bin/env python3
"""Second, independent reader for the OCR gate (tone/EVAL.md): Gemini reads the same slide line crops as ocr.py.

The key is read from the environment (GOOGLE_API_KEY) and sent only as a request header; it is never logged.
Input frames are from a public YouTube lesson.

Agreement is measured where it means something: words whose segment tier (letters, nasal, length; tone/tone_tier.py)
is identical in both readings, so the comparison isolates the tone marks. Unmarked TBUs dominate printed text, so the
gate number is marked_tone_agreement_pct: agreement over TBUs where at least one reader sees a tone mark.
Any reader can fill --out ({frame, box, reader2} per line); R1 used a Claude subagent that saw only the crops (see
tone/ocr/R1-OCR-REPORT.md) because the Gemini key was out of free-tier quota.

  python3 second_reader.py --slides slides.jsonl --frames-dir frames/ --out reader2.jsonl [--model gemini-3.8-flash] [--sample 120]
  python3 second_reader.py --score --slides slides.jsonl --out reader2.jsonl
"""
import argparse, base64, io, json, os, random, sys, time, urllib.request
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tone_tier as T

PROMPT = ("This image is one printed line of N'Ko script (Manding language, right to left). Transcribe it exactly as "
          "Unicode N'Ko text (block U+07C0-U+07FF), keeping every tone mark (U+07EB-U+07F1), the nasalization mark "
          "(U+07F2) and every dot, in logical order. Output only the transcription, nothing else.")


def ask(model, png, key, tries=8):
    """One reading. Retries 429/503 and timeouts with growing backoff; returns '<error ...>' if all tries fail."""
    import urllib.error
    body = {'contents': [{'parts': [{'inline_data': {'mime_type': 'image/png', 'data': base64.b64encode(png).decode()}},
                                    {'text': PROMPT}]}],
            'generationConfig': {'temperature': 0, 'thinkingConfig': {'thinkingLevel': 'low'}}}
    req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                                 data=json.dumps(body).encode(), headers={'content-type': 'application/json', 'x-goog-api-key': key})
    err = 'none'
    for attempt in range(tries):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=300))
            return ''.join(p.get('text', '') for p in d['candidates'][0]['content']['parts']).strip()
        except urllib.error.HTTPError as e:
            err = f'HTTP {e.code}'
            if e.code not in (429, 500, 503): break
        except Exception as e:
            err = type(e).__name__
        time.sleep(min(300, 20 * 2 ** attempt))
    return f'<error {err}>'


def read_all(a):
    key = os.environ['GOOGLE_API_KEY']; done = set()
    if Path(a.out).exists(): done = {(r['frame'], tuple(r['box'])) for r in map(json.loads, open(a.out, encoding='utf-8'))
                                      if not r['reader2'].startswith('<error')}   # errors are retried on resume
    with open(a.out, 'a', encoding='utf-8') as out:
        rows = [r for r in map(json.loads, open(a.slides, encoding='utf-8')) if r['words']]
        if a.sample: rows = random.Random(0).sample(rows, min(a.sample, len(rows)))
        for r in rows:
            if (r['frame'], tuple(r['box'])) in done: continue
            im = Image.open(Path(a.frames_dir) / r['frame']).convert('RGB').crop(r['box'])
            im = im.resize((im.width * 2, im.height * 2), Image.LANCZOS); buf = io.BytesIO(); im.save(buf, 'PNG')
            out.write(json.dumps({'frame': r['frame'], 'box': r['box'], 'reader2': T.nfc(ask(a.model, buf.getvalue(), key))},
                                 ensure_ascii=False) + '\n'); out.flush()


def score(a):
    r1 = {(r['frame'], tuple(r['box'])): r['text'] for r in map(json.loads, open(a.slides, encoding='utf-8'))}
    seg_same = words = tb = tb_agree = marked = either = either_agree = 0
    for r in map(json.loads, open(a.out, encoding='utf-8')):
        if r['reader2'].startswith('<error') or not r['reader2'].strip(): continue   # failed or nothing legible
        w1 = [w for w in r1[(r['frame'], tuple(r['box']))].split() if any(c in T.TBU for c in w)]
        w2 = [w for w in r['reader2'].split() if any(c in T.TBU for c in w)]
        s2 = {}
        for w in w2: s2.setdefault(T.decompose(w)[0], []).append(T.decompose(w)[1])
        for w in w1:
            words += 1; seg, labs = T.decompose(w)
            if seg not in s2: continue
            seg_same += 1; other = s2[seg].pop(0)
            if not s2[seg]: del s2[seg]
            for x, y in zip(labs, other):
                tb += 1; tb_agree += x == y; marked += x not in ('', T.ELIDE)
                if {x, y} - {'', T.ELIDE}: either += 1; either_agree += x == y   # a mark seen by at least one reader
    print(json.dumps({'ocr_words': words, 'words_same_segment_tier_pct': round(100 * seg_same / max(words, 1), 2),
                      'tbus_compared': tb, 'tone_label_agreement_pct': round(100 * tb_agree / max(tb, 1), 2),
                      'marked_share_pct': round(100 * marked / max(tb, 1), 2), 'tbus_marked_by_either': either,
                      'marked_tone_agreement_pct': round(100 * either_agree / max(either, 1), 2)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--slides'); p.add_argument('--frames-dir'); p.add_argument('--out'); p.add_argument('--score', action='store_true')
    p.add_argument('--model', default='gemini-3.8-flash'); p.add_argument('--sample', type=int, default=0)
    a = p.parse_args(); score(a) if a.score else read_all(a)
