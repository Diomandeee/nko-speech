# Round 8: harvest read-aloud phrases from parts of slide lines. Pre-registration (2026-10-25 18:05Z, before any number)

Why: the only change that ever moved tone was continuous read speech (round 5: +17 points on sentences from 2.9 h).
Round 5 required Baba to read a whole slide line; 90% of lines are 9+ words, and only 1.4% were read whole. Self-
training is closed (6b, r7). This round looks for partial readings in the same 532 lessons: no new data, no labels.

## Step 1: harvest (Mac4 CPU)
- Lines: as round 5 (OCR conf >= 0.9, N'Ko words convertible to Latin, no digits), now >= 4 words.
- Windows: every contiguous run of 5 words, stride 2 (a line of 4-5 words is one window). Each window is searched in
  its slide's time span +- 5 s with spot.keyword_scores over T1 emissions (up to 3 Latin variants), exactly as
  line_spot.py does for whole lines.
- Decoys: one window from another lesson per slide window, Latin length within 15%, searched in the same span.
- Threshold: the loosest decoy rate in {0.5%, 0.2%, 0.1%, 0.07%, 0.05%} whose estimated false share (decoy rate /
  hit rate) is <= 5%.
- Merge: hit windows of the same (lesson, frame, line) whose word ranges overlap and whose times run forward are joined
  into one phrase spanning the union of words and times. Phrases with < 0.12 s or > 1.2 s per word are dropped.
  Phrases overlapping a round-5 whole-line hit by > 50% of their time are kept once (the round-5 hit wins).
- Report: windows searched, hit rate, threshold chosen, phrases, hours, words, lessons, length distribution.
- **Go for step 2** if phrase hours (train + held-out) >= 6.0 h, at least twice round 5's 2.9 h.

## Step 2: train
Arm **I**: round 5 E's recipe (init round-2 checkpoint, context layer, 4000 steps, 100 s batches) on Baba words + all
round-8 phrases from training lessons (round-5 phrases included through the merge). Vowel spans of new phrases by CTC
forced alignment through round 5 E (train_tone.py align-phrases). Held-out lessons as always (sha256 byte 0 % 10 == 0).

Held-out sets: (a) the round-5 phrase set (143 sentences), unchanged, for continuity; (b) a new phrase set: every
round-8 phrase from held-out lessons; (c) Baba words.

## Pass rules (I vs round 5 E, greedy + classifier, same scorer)
- Sentences: on (a) I >= E + 2.0 marked-vowel tone accuracy; on (b) I >= E + 2.0.
- Words: I >= E - 1.0. Sentence letters (spaces removed) on (a) within +0.01 of E. Latin within +0.5 pt.

## Not claimed
Partial readings carry more alignment noise at the phrase edges than whole lines; the decoy bound is statistical.
Single speaker (Baba).
