# Round 3: per-vowel tone classifier. Pre-registration (2026-10-24 09:45Z, before any round-3 number)

Why: rounds 1 and 2 (RESULTS-r1.md, RESULTS-r2.md) learned N'Ko letters (~2x better than T1 + conversion) but not
tone: plain CTC over toned characters writes the majority answer, no mark (24% right on marked words vs the text
tagger's 43%). E2t2 passed (AUC 0.66), so the marks do carry pitch. This round changes the model, not the labels.

## Changes from round 2 (all three fixed here; nothing else moves)
1. **Tone is a per-vowel decision, not a CTC symbol.** A classifier over each vowel's span (encoder features pooled
   over the span, mean + max) predicts one of 4 classes: none, high, low, elided. Length is NOT a tone class: it
   lives in the segment tier (߯), so long marks map to their tone class. Mapping: '' -> none; ߫ ߯ ߮ -> high
   (߮, long descending, is Baba's highest-pitched mark in E2t2, mean +1.04 st, 1,026 vowels; reported separately);
   ߬ ߰ -> low; '-' -> elided; rising ߭ ߱ (161 vowels, 0.14%, unlearnable) and combined marks are dropped from
   training and scoring. Loss: cross-entropy with class weights (inverse frequency ^ 0.5, from the training
   vowels), so "none" cannot win by default. Composition back to a written word uses the segment tier's length:
   high -> ߫ (short) / ߯ (long), low -> ߬ / ߰.
2. **Tight spans from forced alignment.** Word and vowel spans come from the E2t/E2t2 MMS alignment
   (e2t/teacher_tbus.jsonl, e2t2/teacher_tbus.jsonl), not from the spot window + 0.25 s pad. Training clips are
   cut at [first vowel start - 0.08 s - 0.05, last vowel end + 0.08 s + 0.05]. Training units still join 3-8 clips
   of one lesson with pauses, and every vowel keeps its span offset inside the unit.
3. **Pitch as an explicit input (arm B and C).** F0 (Praat autocorrelation, 10 ms, 60-450 Hz) is tracked over the
   lesson audio in a window of word +-1.5 s, converted to semitones re that window's median with linear declination
   removed (pitch_evidence.normalize_f0), and stored per clip. Per vowel the classifier gets 6 numbers: mean, slope,
   first-third mean, last-third mean, range, voiced fraction (zeros when unvoiced).

The letter heads stay: `nko` (toned CTC, kept as a second opinion and for letters) and `latin` (anchor, same afvoices
mix). Init: round-2 checkpoint (nko-toned-r2-20261024, sha256 0fe67da13e70...), so letters start where round 2 left
them. 4000 steps, lr 2e-5 encoder / 2e-4 tone head, warmup 200, batch 100 s, bf16, H100.

## Arms (run in parallel, one H100 each, same data, seed and schedule)
- **A**: changes 1 + 2, no pitch input (F0 features zeroed).
- **B**: changes 1 + 2 + 3.
- **C**: as B with the encoder and letter heads frozen; only the tone classifier trains. (Probe: does the round-2
  encoder already carry tone, or does it have to learn it?)

## Data
- Train: tbus hits in lessons with sha256(id)[0] % 10 != 0, both rounds. Held out: tbus hits in the other lessons
  (the same lesson split as rounds 1 and 2). No checkpoint choice on held-out numbers: the last checkpoint is scored.
- The r1 round-1 tbus file predates the 2026-10-23 E2t2 pre-registration but was produced by the same code path.

Data as built (build_r3.py, 09:52Z, before any training): 26,248 hits (24,455 train from 280 lessons, 1,793 held out
from 27), 5.03 h; train vowels none 41,502 / high 7,388 / low 13,744 / elided 8,185. Dropped: 8,097 hits where the
E2t pass had skipped a vowel (unvoiced), 118 with rare marks. Augmentation: train_toned's without the speed change.

## Scoring (held-out hits, tight clips, the model's own letters unless stated)
At test time vowel spans come from the model's own `nko` greedy path (frame of each emitted vowel to the frame of the
next emitted letter), with F0 features from the stored track. Tone labels are composed onto the model's own segment
string (tone_tier.compose) to make a toned word.
1. **Primary, aligned-vowel tone accuracy**: edit-align the hypothesis segment string to the reference segment
   string; on every vowel pair that aligns as a match or substitution, compare the 5-class tone. Reported overall,
   on marked words, per class, and as macro-F1 over the 5 classes. Every held-out word counts (no "matched TBU
   count" filter).
2. **Tone claim (pass/fail)**: on **marked** words, aligned-vowel tone accuracy of the arm > the text tagger run on
   the same hypothesis letters (B1), AND > round 2's own CTC marks on the same letters. Judged on arm B; A and C are
   reported.
3. **Oracle spans**: metric 1 with reference vowel spans and reference letters (classifier alone, upper bound).
4. **No regression**: untoned CER of the letters (tight cut) within +0.02 of round 2 on the same words; afvoices test
   Latin CER within +0.5 of round 2 (13.38).
5. Round 2's pre-registered metrics (toned word acc, toned CER, tone err/TBU) also reported for continuity.

## Not claimed
Single speaker (Baba): a pass means the model hears Baba's tone. About 5% of hits are the wrong word, and the marks
follow pitch moderately (E2t2 AUC 0.66); every system shares that ceiling. Arm differences under ~2 points on
metric 1 are within what a reseed could move (one seed per arm).
