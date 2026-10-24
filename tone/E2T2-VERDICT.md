# E2t2 verdict: PASS (2026-10-24 07:41Z)

Pre-registered in tone/EVAL.md (2026-10-23, before any E2t2 number). Data: lane baba-raw-v2, the 398 Baba lessons
first downloaded 2026-10-23; 198 of them have teacher hits after the same OCR v2 / T1 emissions / spot.py pipeline as
the first 135. Run on Vast 57413667 (pipeline2.sh), pitch_evidence.py teacher, MMS_FA 20 ms aligner.

| Rule (both halves) | Half 0 | Half 1 |
|---|---|---|
| AUC >= 0.65 | 0.665 (95% CI 0.652-0.680) | 0.663 (95% CI 0.647-0.678) |
| Cross-word null AUC within 0.03 of 0.5 | 0.506 (sd 0.008) | 0.504 (sd 0.006) |
| Contrast accuracy >= 60% | 67.7% (2,304 pairs) | 64.8% (3,475 pairs) |

All six conditions hold, so **E2t2 passes**. Pooled: AUC 0.664, contrast 66.0% over 5,779 pairs, 63,750 TBUs from
18,731 hits.

## In plain words
On lessons nobody had looked at, the tone marks Baba writes on his slides match how his voice moves: a vowel written
low (߬) sits on average about 1.3 semitones below one written with no mark (-0.68 vs +0.62 st). When another word's
marks are swapped in, the match drops to chance (0.50), so the signal comes from the marks themselves.

## Caveats
- Half 1's lower 95% bound (0.647) is just under 0.65. The rule is on the point estimate, which passes; the margin is
  thin.
- The effect is real but moderate (AUC 0.66, not 0.9): marks are a noisy guide to pitch, as expected for running
  speech with intonation on top of lexical tone.
- The old within-hit shuffle (pass_e2t) still fails (shuffled AUC 0.615). That is why E2t2 replaced it with the
  cross-word null; see EVAL.md.
- One lesson's audio on the box was truncated and replaced before the audio pass reached it (train-toned/OPS-LOG.md);
  its rows reach 821.8 s, so the full file was used.

## What it means for training
Baba's written tone marks are usable as tone labels for a recognizer, with noise. The round-1 recognizer did not yet
beat the text tagger on marked words (train-toned/RESULTS-r1.md); round 2 is the next test.
