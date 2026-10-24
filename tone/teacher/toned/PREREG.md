# Toned N'Ko recognizer from Baba's teacher hits: pre-registration

Written 2026-10-24 00:05Z on Mac4, before the training set is built and before any training or eval number exists.
Brief: ../TRAIN-BRIEF-toned-nko-2026-10-23.md. No human annotation anywhere in this run.

## Data
- Source: tone/teacher/spot.py hits (T1 emissions), `kind == "slide"`, `score >= threshold` from that run's
  summary.json (round 1: the first 134 lessons, threshold -0.2694), Latin length >= 5 letters.
- Dedupe: one row per (lesson, written word NFC, start_s rounded to 0.01 s). When two different words overlap in
  time by more than half of the shorter span, keep only the higher score (one word per stretch of audio).
- Clip: [start_s - 0.25, end_s + 0.25] from the lesson audio, 16 kHz mono flac.
- Targets per clip: `nko` = tone_tier.written_norm(word) (toned, as written on the slide); `latin` = the hit's
  `latin` field, normalized like train_w2vbert.norm.
- Round 2: the same rules over the 398 lessons first downloaded 2026-10-23 (lane baba-raw-v2), threshold from their
  own spot summary, added once SPOT_DONE lands. The held-out rule below applies to them too.

## Split (by lesson, fixed before any number)
- Held out: lessons whose sha256(lesson id as UTF-8) has first byte % 10 == 0. All their hits are eval only, never
  trained on, never used for checkpoint choice.
- Checkpoint choice: the last checkpoint (step 6000). No selection on held-out numbers.

## Model
- Start from T1 (/workspace/t/final.pt, w2v-BERT 2.0 + adapter + `latin` head). Add a new `nko` CTC head over the
  toned characters of the round-1 training words. Keep `latin`.
- Batches mix teacher clips (nko + latin losses) with RobotsMali/afvoices human-corrected train rows (latin loss
  only, labels from corrected_pairs_290k) about 1:1 by seconds.

## Metrics (held-out hits, greedy CTC decode of the `nko` head)
1. Toned word accuracy: exact match of the decode to written_norm(word).
2. Toned CER: character edit distance / reference length, over all held-out hits.
3. Untoned CER: the same on tone_tier.decompose(...)[0] (segment tier) of decode and reference.
4. Tone-mark error per TBU: for hits whose decoded segment tier has the same TBU count as the reference, the share of
   TBUs whose tone label differs; hits with a different TBU count count every reference TBU as wrong. Reported both
   ways (matched-only and all).
5. Each of 1 to 4 split into "unmarked" words (no tone mark written) and "marked" words.
6. Forgetting: Latin CER of the `latin` head on the afvoices human-corrected **test** split (first 1000 clips <= 16 s,
   transcription normalized with train_w2vbert.norm), T1 before vs the new model after.

## Baselines (same held-out hits)
- B0: T1 `latin` greedy -> latin_to_nko (untoned canonical N'Ko, no marks).
- B1: B0 plus tone/tagger.py (tone-data/tagger.pt) labels composed onto the segment tier.
- The recognizer counts as useful for tone only if its tone-mark error per TBU (metric 4, all hits) is lower than B1's.

## Amendment for round 2 (2026-10-24 05:35Z, after round-1 numbers, before any round-2 number)
- Round 2 trains on round-1 + round-2 training hits from T1 again (not from the round-1 model), same settings,
  6000 steps. Primary result: its last checkpoint on the same metrics.
- Held-out set for round 2 = round-1 held-out hits + round-2 held-out hits (same sha256 rule). Round-1 numbers are
  also re-reported on the round-1 held-out hits alone, so the two rounds compare directly.
- Added secondary metrics (they come from the round-1 inspection, so they are labelled secondary):
  (a) letters found = untoned reference is a substring of the untoned output; (b) marks right given letters found;
  (c) every metric again on a tight cut of the held-out clips (pad 0.05 s instead of 0.25 s).
- Tone claim for round 2: the model has to beat B1 on (b) for **marked** words, not only on metric 4.

## Not claimed
- Hits are about 95% precise by the decoy estimate, so up to ~5% of held-out references may be the wrong word.
  This caps every metric and applies equally to baselines and model.
- The E2t2 verdict (teacher marks vs pitch) decides how much to trust the tone labels; it does not change this setup.
