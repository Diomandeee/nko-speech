# Round 4: recovered words, same recipe. Results (2026-10-24 13:25Z)

Rules: PREREG-r4.md (12:10Z, amended twice before any number: the faster recipe was withdrawn after two
out-of-memory runs, so round 4 = round 3 arm A's recipe on the larger set). Data: 31,365 train hits (7,541 more than
round 3; vowels the aligner found unvoiced carry class -1 and are ignored), 2,424 held-out hits from 27 unseen
lessons. Box: Vast H100 NVL 57510899, 41 min. Files: eval-r4/.

## Round 4 vs round 3 arm A, both scored on the round-4 held-out set (same clips)

| | Round 4 | Round 3 arm A | Tagger (R4 letters / R3 letters) | CTC marks (R4 / R3) |
|---|---|---|---|---|
| Marked-word aligned-vowel tone acc | 68.3% | **68.9%** | 63.3% / 64.7% | 60.7% / 62.9% |
| Marked macro-F1 | 0.676 | 0.681 | 0.608 / 0.626 | 0.585 / 0.602 |
| Recall high / low / none / elided | 0.38 / 0.61 / 0.83 / 0.89 | 0.36 / 0.62 / 0.84 / 0.91 | | |
| Untoned CER (letters) | 0.317 | **0.311** | | |
| Toned CER (classifier marks) | 0.390 | **0.378** | | |
| afvoices test Latin CER | **0.1352** | 0.1362 | | |

Verdicts (PREREG-r4):
- Tone claim: **PASS** (68.3 > 63.3 tagger, > 60.7 CTC marks).
- Against round 3: 68.3 >= 68.9 - 1.0: **PASS**, and the difference (-0.6) is under the 2-point noise band, so the
  pre-registered reading is **"no change"**. The 7,541 recovered words did not move tone, letters or Latin.
- No regression: untoned CER +0.006 (limit +0.02), Latin -0.001: **PASS**.

Reading: the model is data-saturated for this setup at ~25K words; 29% more of the same kind of data does nothing.
The remaining error is not a data-quantity problem. Candidates: label noise (about 5% wrong-word hits, marks that
follow pitch only moderately, E2t2 AUC 0.66), the single speaker, and the model's reading of word-internal tone
context (the classifier sees one vowel's span at a time, no neighbours).

## Secondary: lexicon-constrained decoding of the letters (rescore_lexicon.py, CPU on Mac4)

CTC prefix beam (width 16) over the `nko` head, best hypothesis whose words are all in written_lexicon.txt (189K
toned written forms) within 6 nats of the top, else greedy.

| Model | Found in lexicon | Toned CER greedy -> lexicon | Marked tone acc of the lexicon word's own marks |
|---|---|---|---|
| Round 4 | 66.7% | 0.380 -> **0.359** | 63.1% (classifier: 68.3%) |
| Round 3 arm A | 70.3% | 0.369 -> **0.345** | 65.1% (classifier: 68.9%) |

The lexicon fixes letters (about 2 CER points) and its marks beat the CTC marks (65.1 vs 62.9) but not the
classifier. Not yet done: lexicon letters + classifier marks together (the classifier's spans would have to be
re-derived on the lexicon string). That combination is the obvious next decode-side step.

## Recommendation
Keep round 3 arm A (nko-tone-r3-A-20261024) as the reference model. Round 4's checkpoint is kept as a replicate:
two independent runs within 0.6 points of each other on 2,424 held-out words is itself useful evidence that the
68-69% figure is stable.
