# Round 3: per-vowel tone classifier. Results (arm B 2026-10-24 10:45Z; arms C and A pending)

Rules: PREREG-r3.md (written 09:45Z, before any number). Data: 24,455 train hits / 1,793 held-out hits from 27 unseen
lessons, tight aligned clips. Init: round-2 checkpoint. Arm B = per-vowel classifier (none/high/low/elided) over the
model's own vowel spans with 6 F0 features, class-weighted loss, letters kept. 4000 steps, 38 min, Vast H100
(contract 57497575). Files: eval-r3/ (eval_B.json, eval_r2base.json, hyps, train log).

## Primary: aligned-vowel tone accuracy, held-out, the model's own letters

| System (same letters unless stated) | Marked words acc | Marked macro-F1 | All acc | All macro-F1 | Recall high / low / none / elided |
|---|---|---|---|---|---|
| **Arm B classifier** | **67.5%** | **0.666** | 73.0% | **0.665** | **0.37 / 0.61** / 0.81 / 0.88 |
| CTC marks (arm B's `nko` head) | 61.7% | 0.595 | 73.2% | 0.621 | 0.20 / 0.43 / 0.93 / 0.81 |
| Text tagger on the same letters | 64.0% | 0.622 | 69.6% | 0.621 | 0.26 / 0.57 / 0.79 / 0.89 |
| Oracle: reference letters + aligner spans | 60.9% | 0.585 | 67.3% | 0.587 | 0.29 / 0.59 / 0.78 / 0.65 |
| Round-2 checkpoint, its CTC marks | 57.1% | 0.523 | 71.1% | | |
| Round-2 checkpoint, tagger on its letters | 60.8% | 0.576 | 67.1% | | |

2,987 aligned vowels in marked words, 4,995 overall.

**Tone claim (PREREG rule 2): PASS.** On marked words arm B beats the tagger (67.5 vs 64.0) and the CTC marks
(67.5 vs 61.7) on the same letters. The gain is where it should be: high tone recall 0.37 vs 0.20/0.26, low 0.61 vs
0.43/0.57, at the cost of more marks on unmarked vowels (none recall 0.81 vs 0.93 for CTC).

## No regression (PREREG rule 4): PASS
| | Round-2 ckpt on these clips | Arm B |
|---|---|---|
| Untoned CER (letters) | 0.350 | **0.319** |
| Toned CER (CTC marks) | 0.402 | 0.377 |
| Exact toned word (CTC marks) | 9.9% | 13.2% |
| afvoices test Latin CER | 0.1338 | 0.1357 (+0.002, limit +0.5 pt) |

Training on tight aligned clips also improved the letters.

## Round-2 continuity metrics (arm B, composed words)
Classifier marks: toned CER 0.391, exact word 13.7% (marked words 12.4%). CTC marks: 0.377 / 13.2% (marked 8.7%).
The classifier wins on marked words and loses a little overall because it writes more marks on unmarked vowels; each
wrong mark is one character error.

## Arm C: frozen encoder, classifier + F0 only (10:54Z, 4 min of training)

| System (round-2 letters) | Marked acc | Marked macro-F1 | Recall high / low / none / elided |
|---|---|---|---|
| Arm C classifier | 62.7% | 0.584 | 0.22 / 0.65 / 0.74 / 0.87 |
| Tagger on the same letters | 60.8% | 0.576 | 0.18 / 0.56 / 0.78 / 0.89 |
| Round-2 CTC marks | 57.1% | 0.523 | 0.10 / 0.34 / 0.94 / 0.80 |

Reading: the round-2 encoder's features plus pitch already carry some tone (+1.9 points over the tagger without
touching the encoder), but letting the encoder learn (arm B) adds another +4.8 points and doubles high-tone recall.
Letters are round 2's (untoned CER 0.352), as expected for a frozen model.

## Arm A: as B without the pitch input (11:36Z)

| Arm | Marked acc | Marked macro-F1 | All acc | Recall high / low / none / elided | Untoned CER | Latin CER |
|---|---|---|---|---|---|---|
| A (no F0) | **68.3%** | **0.673** | **74.2%** | 0.36 / 0.62 / 0.84 / 0.89 | **0.315** | 0.1362 |
| B (F0 features) | 67.5% | 0.666 | 73.0% | 0.37 / 0.61 / 0.82 / 0.90 | 0.319 | 0.1357 |
| C (frozen, F0) | 62.7% | 0.584 | 69.4% | 0.22 / 0.65 / 0.74 / 0.87 | 0.350 | 0.1338 |
| Tagger (on A's letters) | 64.0% | | 70.2% | | | |
| CTC marks (A's own) | 62.8% | | 73.6% | | | |

A and B are the same within noise (PREREG: differences under ~2 points are not meaningful with one seed). So the
6 hand-made F0 numbers add nothing: the encoder gets the pitch from the spectrogram once the loss asks for a
decision per vowel. What mattered was (1) the per-vowel head with class weights and (2) the tight aligned spans.
Arm A passes every pre-registered condition as well (tone claim 68.3 > 64.0 and > 62.8; letters 0.315 vs round 2's
0.350; Latin +0.002).

## Conclusion
Round 3 changes the verdict from round 2: a per-vowel classifier on top of the round-2 encoder hears Baba's tone,
beating the spelling-only tagger by about 4 points on marked words and the CTC marks by about 6, while the letters
improve. The pitch input is unnecessary. Recommended checkpoint: arm A (simpler, no F0 at test time).

## Notes
- The oracle (reference letters + aligner spans) scores lower than the model's own spans. The classifier was
  trained on aligner spans inside joined, augmented units, yet at test time it fits its own CTC spans better. The
  aligner spans are 20 ms MMS onsets and often shorter than the vowel; the CTC span runs to the next letter.
- One speaker. A pass means the model hears Baba's tone.
- Arms C (frozen encoder) and A (no F0) decide how much of this comes from the encoder learning vs the pitch input.
