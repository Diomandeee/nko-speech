# Phase 6b: self-training on unlabelled lesson speech. Pre-registration (2026-10-24 19:05Z, before any number)

Why: only 1.4% of slide lines are read aloud; the other ~400 h of Baba's speech have no labels. Round 5 showed that
continuous-speech supervision is what moves tone. This phase asks whether the round-5 model's own transcripts, filtered
by three independent checks, can serve as that supervision.

## Scope (fixed now)
A quarter of the non-held-out lessons: those with sha256(lesson id) byte 2 % 4 == 0 (list: r6b_subset_lessons.txt).
Held-out lessons (byte 0 % 10 == 0) are excluded from decoding entirely: their audio is never used, labelled or not.
If this quarter passes, the same recipe scales to the rest in a later phase with no new decisions.

## Pseudo-labels
1. Decode every subset lesson with round 5 arm E: 20 s windows, 1 s hop overlap trimmed (keep the middle 18 s of each
   window's output, by frame), greedy letters, classifier marks on the model's own spans (the reference decoder of
   phase 6a), per-vowel class probability, per-frame letter max-probability.
2. Cut candidate segments at pauses: a run of >= 6 blank frames (240 ms) splits segments; keep segments of 2-12 s with
   >= 3 words.
3. Keep a segment only if ALL three hold:
   (a) **lexicon**: >= 80% of its words, marks removed, are in written_lexicon.txt (marks removed);
   (b) **pitch**: F0 (Praat, 10 ms) over the segment in semitones re the segment median; among vowels the classifier
       marked high or low, >= 65% agree in sign (high above the median, low below), with at least 4 such vowels;
   (c) **confidence**: mean per-vowel class probability >= 0.80 and mean per-frame letter max-probability >= 0.70.
   Each filter's pass rate is reported, and the kept hours. Expected yield is unknown; it is a result, not a tunable.
4. Kept segments become units like round-5 phrases (text = the model's toned transcript, vowel spans from its path).

## Training
Arm F: round-5 arm E's recipe (init round-2 checkpoint, words + phrases, context layer, 4000 steps) plus the kept
pseudo-phrases as extra units, sampled so that pseudo-phrases are at most half of the teacher seconds per batch.
Arm G (control): identical to F, but every pseudo-phrase's tone classes are shuffled among its own vowels (same class
counts, wrong positions); letters unchanged. G separates "more audio with letters" from "the marks themselves".
Reference: round 5 arm E, re-scored on the same held-out sets with the same scorer.

## Pass rules (held-out sets, greedy + classifier decoder)
- Sentences: F >= E + 2.0 on marked-vowel tone accuracy AND F >= G + 1.0.
- Words: F >= E - 1.0.
- Letters: F's untoned CER (spaces removed) within +0.01 of E on sentences; Latin within +0.5 pt.
- G is reported in full; if G matches F, the audio helped but the marks did not, and step 3 stops there.

## Not claimed
Pseudo-labels inherit E's habits; the pitch filter is the only check independent of E. Single speaker. Yield and
filter pass rates are descriptive. A pass on this quarter justifies the remaining three quarters, not more.
