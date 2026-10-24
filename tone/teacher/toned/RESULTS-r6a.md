# Phase 6a: one decoder for letters and marks. Results (2026-10-24 18:55Z)

Rules: PREREG-r6a.md (two amendments before any test number: letters-only LM; dev split redrawn to 40% of each set's
held-out lessons by sorted hash, grid extended). Model: round 5 arm E, unchanged. LM: order-6 character model over
nicolingua-0005-nqo text + 189K lexicon forms, marks stripped (`lm/nko_letters6.pkl`, build_lm.py). Decoder: CTC prefix
beam (16) with shallow fusion, then the classifier on the chosen string's forced-aligned vowel spans (lm_beam.py,
train_tone.py eval --lm). Dev grid (eval-r6a/grid_dev.json): alpha 1.2, beta 0.5 by mean dev CER. Box: RTX 4090.

## Test split (word lessons 16 of 27, phrase lessons 11 of 18; 1,714 words, 97 sentences)

| | Words: letters CER (spaces removed) | Words: marked-vowel tone | Phrases: letters CER | Phrases: marked-vowel tone |
|---|---|---|---|---|
| E greedy + classifier (reference) | 0.340 | 70.0% | **0.100** | **81.6%** |
| **E LM + classifier** | **0.306** | **70.8%** | 0.114 | 81.2% |
| LM string's own marks | | 66.6% | | 82.1% |
| Tagger on LM letters | | 70.5% | | 76.7% |
| Exact letters (word right, marks aside) | 25.3% -> 34.5% | | 6.2% -> 4.1% | |

Dev split, same direction: words 0.329 -> 0.294, phrases 0.093 -> 0.092; tone 69.0 -> 68.9 and 91.0 -> 90.9.

## Verdicts (PREREG-r6a)
- Words: CER better by >= 0.010 (0.034): **PASS**; tone not worse by > 0.5 (+0.8): **PASS**.
- Phrases: CER better by >= 0.010: **FAIL** (worse by 0.014); tone not worse by > 0.5 (-0.4): PASS.
- The decoder claim fails as pre-registered (both sets were required).

## Reading
- On isolated word clips, where E's letters are weakest (CER 0.34), the text LM fixes a tenth of the errors and lifts
  exact-word accuracy from 25% to 35%. Tone is untouched because the classifier, not the LM, decides marks.
- On sentences, E's letters are already good (CER 0.10) and the LM over-rides correct acoustics with text priors
  (alpha 1.2 was chosen on a dev mean dominated by words). A per-set alpha would likely be neutral-to-small on
  sentences, but that was not pre-registered and the expected gain is small.
- Whole-lesson transcription is continuous speech: **keep greedy + classifier as the reference decoder.** Use the LM
  path only for isolated-word inputs (dictionary lookups, single-word prompts), where it is a clear win.
- The LM's own marks (82.1%) match the classifier on sentences, which says the LM text and the classifier agree on
  most sentence tone; on words the classifier is 4 points better than the LM's marks.

## Cost and time
RTX 4090 at $0.36/h, about 1 h including staging; beam decoding runs ~8 clips/s on CPU-side Python, fine offline.
