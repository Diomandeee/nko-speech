# Round 5, step 1: toned phrases from whole slide lines. Results (2026-10-24 14:55Z)

Rules: PREREG-r5.md. Run: train-toned/line_spot.py over all 532 lessons on Mac4 (9 CPU workers, 4 min), T1 emissions
and slide times for every lesson, 194,139 slide lines of >= 3 words (174,382 of them 9+ words: OCR lines are
sentences), 188,265 decoy lines. Files: r5/lines/ (per-lesson rows, hits.jsonl at the 2% threshold, summary.json).

## Threshold sweep (decoy rate -> threshold; hits de-duplicated by lesson, text, start)

| Decoy rate | Threshold | Line hit rate | Est. false share | Unique hits | Hours | Words | Lessons | Contain a word hit |
|---|---|---|---|---|---|---|---|---|
| 2% | -1.738 | 9.7% | 20.6% | 15,685 | 22.7 | 185,392 | 336 | |
| 1% | -1.512 | 7.4% | 13.6% | 11,784 | 16.5 | | 332 | |
| 0.5% | -1.216 | 5.4% | 9.3% | 8,534 | 11.8 | | 322 | |
| 0.2% | -0.803 | 3.3% | 6.1% | 5,140 | 7.1 | 61,059 | 297 | 72% |
| 0.1% | -0.555 | 1.9% | 5.2% | 2,986 | 4.0 | 35,116 | 267 | 76% |
| **0.07%** | **-0.464** | 1.4% | **4.9%** | **2,173** | **2.86** | **24,897** | **250** | 76% |
| 0.05% | -0.383 | 1.0% | 5.0% | 1,513 | 1.9 | 16,740 | 234 | 76% |

## Go / no-go: **GO**
The pre-registered bar (>= 2.0 h at <= 5% estimated false share) is met at threshold -0.464: 2.86 h of toned phrases,
2,173 lines averaging 11.5 words and 4.7 s, from 250 of the 532 lessons. Below that threshold the false share
flattens at about 5%: the decoy tail is heavy, so stricter thresholds buy little precision and cost hours.

## What the phrases add
- Three quarters of the hit lines contain at least one existing word hit, so they mostly cover moments the model
  already sees, but as whole sentences: the words between the hits, the word order, and tone across word
  boundaries. Isolated-word clips had none of that.
- 24,897 toned words in running speech vs 33,789 isolated words today.
- Baba reads only a small part of his slides verbatim: 1.4% of lines at this precision. Most of the 400 h is
  explanation around the slide, which no slide text labels.

## Caveats
- A hit means the line's Latin reading matches T1's hearing closely over the whole span; paraphrase with the same
  words would also score. The 5% false share is a statistical bound from decoys, not a per-line guarantee.
- OCR errors inside a line become label errors inside the phrase (round-3 word hits had the same exposure).
