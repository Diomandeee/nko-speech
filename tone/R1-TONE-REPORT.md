---
status: current
describes: [tone/tagger.py, tone/pitch_evidence.py, tone/results/]
owner_lane: nko-speech-ondevice-rebuild
---

# R1-b: tone from text (E1) and tone in our speech (E2), 2026-10-22

Definitions and pass rules: tone/EVAL.md, written before any number here. **E1: the tagger beats every baseline by a
wide margin. E2: FAIL against the pre-registered gate.** The pitch signal is real (well above the shuffle control on
both sets), but it is weak: tune AUC 0.58, dev 0.53, gate 0.65. Per EVAL.md the tone tier stays text-only until E2
passes, and E3 is not built.

## E1: text tagger

`tone/tagger.py train --data tone-data --epochs 4` on Mac4 CPU (6 threads, about 55 min per epoch). Dev TBU error by
epoch: 10.78, 9.13, 8.10. A planned Mac4 reboot test (fleet supervisor, 12:59 EDT) stopped the run during epoch 4,
so it never reached its own test step. The best-on-dev checkpoint (epoch 3, saved before the reboot) was scored with the new
`tagger.py test` subcommand. The one-cycle LR schedule was set for 4 epochs, so epoch 3 is not fully annealed; a
complete run would likely be a little better. Checkpoint: manifest `nko-tone-tagger-20261022` (sha256 2cf99b60...).

| Test set | System | TBU err | Marked-TBU err | Elision err | Word acc | Ambiguous-word acc |
|---|---|---|---|---|---|---|
| wiki (72,536 TBUs) | no marks | 66.40 | 100 | 100 | 16.24 | 10.27 |
| | majority | 61.42 | 54.28 | 100 | 33.55 | 31.77 |
| | word lexicon | 15.86 | 15.90 | 16.22 | 79.41 | 80.72 |
| | **tagger (epoch 3)** | **9.73** | **10.98** | **9.27** | **85.95** | **86.83** |
| baba (111,955 TBUs) | no marks | 67.76 | 100 | 100 | 20.06 | 13.16 |
| | majority | 58.69 | 53.24 | 100 | 40.12 | 37.42 |
| | word lexicon | 18.56 | 17.83 | 20.58 | 79.11 | 80.34 |
| | **tagger (epoch 3)** | **7.23** | **7.87** | **6.55** | **90.62** | **90.81** |

Baba's own prose (held out by 100-line blocks) is easier for the tagger than Wikipedia: his writing is consistent
and well represented in train through his other nicolingua files. Files: `results/baselines.json`,
`results/tagger_result.json`.

## E2: is text tone audible in our speech?

`tone/pitch_evidence.py run` on afvoices tune (1,114 clips, read speech) and kunkado-test dev (600 clips,
conversation), T1 CTC alignment of the human Latin reference, Praat F0 per syllable span.

| Set | Tagger | AUC @0.8 (95% CI) | Shuffle | Contrast acc @0.8 | AUC @0.95 | Contrast @0.95 |
|---|---|---|---|---|---|---|
| tune | epoch 1 | 0.578 (0.561-0.594) | ~0.50 | 57-58% | 0.585 | |
| tune | epoch 3 | **0.582** (0.565-0.599) | 0.503 | 58.79% (973 pairs) | 0.597 | 60.85% (562) |
| dev | epoch 1 | 0.524-0.539 | ~0.50 | 53-56% | | |
| dev | epoch 3 | **0.526** (0.506-0.544) | 0.498 | 52.73% (660 pairs) | 0.549 | 56.25% (352) |

Gate: AUC >= 0.65 at 0.8 on both sets, shuffle within 0.03 of 0.5 (met), contrast >= 60% (not met at 0.8). **Fail.**

**The tagger is not the bottleneck.** Cutting its test error by a quarter (epoch 1 to 3) moved tune AUC by 0.004.
What limits E2 sits on the audio side or in the language itself: CTC spans are peaky at 40 ms, F0 per span is a
mean over very few voiced frames, the conversational set is harder on every number, and Bambara lexical tone (the
audio) does not always match the Maninka-leaning written N'Ko the tagger learned.

### Exploratory (not part of the pass rule; `pitch_evidence.py analyze`, `results/e2/*_explore_ep3.json`)

| | tune @0.8 | tune @0.95 | dev @0.8 | dev @0.95 |
|---|---|---|---|---|
| AUC without each clip's last word | 0.581 | 0.603 | 0.529 | 0.555 |
| AUC, word-initial TBUs only | 0.575 | 0.596 | 0.522 | 0.545 |
| Contrast, adjacent pairs across words | 58.76% (948) | 60.85% (562) | 53.17% (630) | 56.61% (348) |
| Contrast, adjacent pairs inside one word | 60.0% (25) | (0) | 43.3% (30) | 25.0% (4) |
| **AUC unmarked vs low** | **0.589** | **0.605** | **0.564** | **0.597** |
| **AUC high vs unmarked** | **0.492** | **0.492** | **0.464** | **0.453** |

- Phrase-final lowering is not what hides the signal: dropping the last word changes nothing.
- Within-word high/low pairs are too rare to say anything (written N'Ko rarely marks two different tones inside one
  word next to each other).
- **What an unmarked TBU sounds like, measured:** in both sets an unmarked vowel is pitched like a high one (high vs
  unmarked is at or below 0.5) and separates from low as well as written high does. Mean F0 per label, tune:
  none +0.12 st, ߫ +0.11, ߬ -0.24, ߰ -0.37. This is the first evidence from our own audio for how to read "no mark",
  which no source we could read settles. It is exploratory, found after the gate was set, so the gate is not
  rescored with it. It goes into the next E2 definition as a pre-registered variant (high = ߫ ߯ or unmarked).

## Decision

- Tone tier ships text-only (the tagger), per EVAL.md. The pitch rescoring step in the plan's R4 pipeline is not
  justified by our data yet.
- E3 is not built (it needs E2 and the OCR gate; the OCR gate passed, see tone/ocr/R1-OCR-REPORT.md).
- Next E2 round, written into EVAL.md before running it: unmarked joins high; spans from a finer aligner (forced
  alignment on 20 ms frames, or the R2 winner's own alignments as the plan already requires); a read-speech set in
  the same dialect as the written text, i.e. Baba's or Djoko's Maninka once an N'Ko head can align it.

## Reproduce

```
python3 tone/tagger.py test --data tone-data --ckpt tagger.pt
python3 tone/pitch_evidence.py run --set tune --refs tune_index.jsonl --logits run_T1/tune_logits.npz --ckpt tagger.pt --out e2
python3 tone/pitch_evidence.py analyze --tbus e2/tune_tbus.jsonl
```

E2 records (per-TBU label, probability, F0, span) for both sets: manifest `nko-e2-tbus-ep3-20261022`. Measured on
Mac4, code at 667ef89 plus the `test` and `analyze` subcommands added in this change.
