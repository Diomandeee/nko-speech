# Phase 6b: self-training on unlabelled lesson speech. Results (2026-10-24 23:40Z)

Rules: PREREG-r6b.md (19:05Z, before any number). Box: Vast H100 PCIE 57551907 (South Africa, $2.50/h), through
Vast's SSH proxy. Files: eval-r6b/ (evals, hypotheses, segments_all.jsonl, pseudo_index.jsonl, logs).

## Pseudo-labels (a fixed quarter of the non-held-out lessons: 123 lessons, 84.9 h)

| | Count | Share of candidates |
|---|---|---|
| Candidate segments (2-12 s between pauses, >= 3 words) | 30,633 | |
| Pass lexicon (>= 80% of words in the written lexicon) | 26,412 | 86.2% |
| Pass confidence (vowel class prob >= 0.80, letter prob >= 0.70) | 22,439 | 73.3% |
| Pass pitch (>= 4 high/low vowels, >= 65% agree with F0 sign) | 7,879 | 25.7% |
| **Kept (all three)** | **5,370 segments, 5.69 h**, 101 lessons | 17.5% |

Where the pitch check applies, round 5 E's marks on free speech agree with measured pitch at a median of 57%: the model
is confident but often wrong about tone on speech it was not trained on, which is what the pitch filter is there for.

## Held-out results (greedy + classifier decoder; same scorer for all three)

| | Sentences: marked tone | Sentences: letters CER* | Words: marked tone | Words: letters CER* | Latin CER |
|---|---|---|---|---|---|
| Round 5 E (reference) | 85.2% | **0.098** | 69.8% | **0.337** | 0.1362 |
| **F: + pseudo-phrases** | **86.5%** | 0.100 | **72.4%** | 0.366 | **0.1344** |
| G: + pseudo-phrases, marks shuffled (control) | 55.2% | 0.102 | 65.8% | 0.335 | 0.1339 |

*untoned CER with spaces removed (the fair letter metric; see RESULTS-r5.md).
Per-class recall on sentences, F vs E: high 0.79 vs 0.76, low 0.84 vs 0.83, none 0.92 vs 0.91.

## Verdicts (PREREG-r6b)
- Sentences, F >= E + 2.0: **FAIL** (+1.3).
- Sentences, F >= G + 1.0: PASS (+31.3).
- Words, F >= E - 1.0: PASS (+2.6, a gain beyond the ~2-point noise band).
- Letters on sentences within +0.01 of E: PASS (+0.002). Latin within +0.5 pt: PASS.
- **The self-training claim fails as pre-registered** (the sentence gain is under the 2-point bar).

## Reading
1. The pseudo-marks carry real tone information: shuffling them collapses sentence tone to 55% (G), so F's marks are
   far from noise. But on held-out sentences they add only +1.3 points to a model that is already at 85%.
2. Isolated words gain +2.6 on tone, but lose 0.029 on letters: F writes more letters around short clips, the same
   continuous-speech habit seen in round 5. Not a clean win for isolated words either.
3. Scaling the same recipe to the other three quarters is not justified by the pre-registered rule.
4. Most likely limit: E's pseudo-marks are only 57% pitch-consistent on free speech, and the 26% that pass the pitch
   filter are the easy cases E already gets right. More of them add little new.

## Recommendation
Keep round 5 E as the reference model. F is kept (nko-tone-r6b-F-20261024) as the best isolated-word tone model, with
its letter caveat. The next real gain needs new supervision, not more of the model's own: a second speaker (phase 6c)
or human-free sources of new read speech.

## Cost
About 4.6 h of H100 PCIE (staging 70 min, decode 70 min, F and G 65 min each, evals 15 min): ~$11.5.
