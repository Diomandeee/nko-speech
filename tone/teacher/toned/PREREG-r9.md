# Round 9: re-harvest slide-line readings with round 8's own N'Ko hearing. Pre-registration (2026-10-25 23:20Z)

Written before any round-9 number. Reference model: round 8 I (nko-tone-r8-I-20261025).

Why: every harvest so far listened through T1 (a Latin-letter model), so each slide word was searched as its Latin
spellings. Round 8 I hears N'Ko letters directly and better (letters CER on held-out phrases 0.199 vs 0.390 for round 5
E). Searching the same slide windows with I's `nko` head should find readings the Latin route missed. Labels stay
external: the match uses letters only (tone marks removed on both sides), and the tone of every kept word comes from the
slide text, never from the model.

## Step 1: N'Ko emissions (GPU box)
I's `nko` head over all 532 lessons: 20 s windows, middle 18 s kept (as phase 7), log-probs at 40 ms. Tone-mark classes
(߫߬߭߮߯߰߱߳) are merged into blank (their probability added to blank), so the search sees letters only.
Saved per lesson in the T1 emissions format (lp, vocab, frame_s).

## Step 2: window search (same box, CPU)
window_spot.py with `--script nko`: every 5-word window (stride 2) of every 4+-word slide line; the search key is the
window's written words with tone marks removed, joined by spaces (no Latin variants). Decoys, threshold rule (loosest
decoy rate in {0.5%, 0.2%, 0.1%, 0.07%, 0.05%} with est. false share <= 5%), merge and rate filters exactly as round 8
(build_r8.py). Phrases overlapping a round-8 or round-5 phrase by > 50% of their time are counted as "already found"
and not duplicated.

## Go rule for step 3
New phrase hours (not already found) >= 4.0 h (about +30% over round 8's 13.3 h of training phrases).

## Step 3: train arm J
Round 8 I's recipe (init round-2 checkpoint, context layer, 4000 steps, 100 s batches) on Baba words + round-5
sentences + round-8 phrases + new round-9 phrases (training lessons only; held-out rule unchanged). New phrases are
force-aligned through I.

## Held-out sets and pass rules (J vs I, same scorer)
- (b) round-8 held-out phrases (865): J >= I + 2.0 marked-vowel tone accuracy. **Primary.**
- (a) round-5 sentences (143): J >= I - 1.0. (c) words: J >= I - 1.0.
- (d) new round-9 held-out phrases: reported (I and J both scored).
- Letters (spaces removed) on (a) and (b) within +0.01 of I. Latin within +0.5 pt.

## Amendment (2026-10-25 23:35Z, before any round-9 number)
To cut the capped Wi-Fi upload from ~2.3 h to ~45 min, the 532 lessons' audio is re-encoded on Mac4 to 16 kHz mono Opus
at 32 kbps before transfer (all models consume 16 kHz mono). Round-9 emissions, the search and the new phrase clips (train
and held-out) use this audio; earlier sets keep their original clips. Mac4's own GPU (MPS) runs the model at ~16x real
time (benchmarked on a 23-min lesson), ~21 h for all 532 lessons, so the GPU stages stay on the rented box; Mac5 was
unreachable at the time.

## Not claimed
Selection by I's letters favours readings I already hears; the labels are still the slide text. About 3.5% false hits
were tolerated in round 8; the same bound applies. Single speaker.
