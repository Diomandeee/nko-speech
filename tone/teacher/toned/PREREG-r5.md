# Round 5, step 1: toned phrases from whole slide lines. Pre-registration (2026-10-24 14:50Z, before any number)

Goal: use the 532 lessons' full speech, not only matched single words. Baba's slides carry whole lines (sentences)
in toned N'Ko; when he reads a line aloud, aligning the line to the speech yields multi-word toned supervision with
tone context. Step 1 measures how much of that exists. Steps 2 (training) and 3 (self-training) are pre-registered
only after step 1's numbers, in their own sections.

## Method (line_spot.py, same machinery as tone/teacher/spot.py)
- Lines: OCR rows (lessons_ocr_v2.jsonl for the first 134 lessons, lessons_ocr_v2_new.jsonl for the 398) with
  conf >= 0.9, split into N'Ko words; keep lines with >= 3 words, each convertible by labels/latin_to_nko.nko_to_latin,
  no digits. Per frame, as spot.py: the slide is on screen from its time to the next frame's, window widened 5 s each
  side. Duplicate (lesson, line text) within one frame are searched once.
- Latin forms: up to 3 variants per line (the k-th Latin spelling of every word, k = 1..3 where available), joined
  with a space when T1's vocabulary has one. Score = spot.keyword_scores: free-start free-end CTC Viterbi over T1's
  40 ms log-probs normalised by the frame's best class; mean shortfall per character, 0 = perfect.
- Decoys: for every slide line, one line from another lesson with character length within 15%, not on this slide,
  searched in the same window. Threshold = the score 2% of decoys reach (DECOY_RATE 0.02). A slide line at or above
  it is a hit. Hits are de-duplicated by (lesson, line text, start_s rounded to 0.5 s).
- Reported: lines searched, hits, hit rate, est. false-hit share (0.02 / hit rate), hours of hit audio
  (sum of end - start), hits by word count (3, 4-5, 6-8, 9+), per-lesson counts, how many of the 532 lessons
  contribute, and the overlap with the existing word hits (share of hit lines containing >= 1 word hit).

## Go / no-go for step 2 (fixed now)
- GO if hit lines total >= 2.0 h of audio at est. false-hit share <= 5% (threshold may be raised to reach 5%; the
  hours are then counted at the raised threshold).
- Otherwise step 2 is not run on lines; the report says so and what the hit rate was.

## Step 2: train with the phrases (pre-registered 2026-10-24 15:00Z, after step 1's numbers, before any step-2 number)
Data: the round-4 word set (r4) plus the step-1 phrase hits at threshold -0.464 (2,173 lines, 2.86 h), cut at the
line's CTC span +-0.25 s from the lesson audio, 16 kHz flac. Phrase targets: the toned line text (words joined by
spaces). Same lesson split: phrases from held-out lessons form a second held-out set ("phrase set") and never train.
Vowel spans for phrases: a one-off forced alignment of each phrase's segment string through the round-3 arm A `nko`
head (CTC Viterbi, pitch_evidence.ctc_align) before training; vowels whose alignment fails get class -1.

Arms (same recipe as round 3 arm A: init round-2 checkpoint, 4000 steps, 100 s batches, checkpointing on):
- **D**: words + phrases, per-vowel head as before (phrases simply added as units, 1 phrase = 1 unit).
- **E**: as D plus a context layer: a 1-layer bidirectional GRU (hidden 256) over the sequence of pooled vowel
  vectors of each unit (word or phrase, in time order) before the 4-class head, so a vowel's decision sees its
  neighbours.
Reference: round 3 arm A and round 4, re-scored on the same held-out sets.

Pass rules:
- On the round-4 word held-out set (2,424 words): marked-word aligned-vowel tone acc >= round 3 arm A - 1.0 for the
  arm to count at all (no regression on words).
- Claim, judged on E: on the phrase held-out set, marked-word aligned-vowel tone acc > round 3 arm A by >= 2.0 points,
  AND > the tagger on E's own letters. D is reported to separate "more data" from "context".
- Letters: untoned CER on the phrase set reported for all; E within +0.02 of D.
- Latin: afvoices test CER within +0.5 pt of round 3 arm A.

## Not claimed
- The CTC span of a hit is tight around the spoken words; clip edges for training will be padded as in round 3.
- A hit means the line's Latin reading matches T1's hearing; it does not prove Baba read the line verbatim (he may
  paraphrase and still score). The decoy rate bounds false hits statistically, not per line.
