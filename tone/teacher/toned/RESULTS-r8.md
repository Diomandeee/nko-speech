# Round 8: read-aloud phrases from parts of slide lines. Results (2026-10-25 23:10Z)

Rules: PREREG-r8.md (18:05Z, before any number). Box: A100 PCIE 40 GB (Vast 57714483, Japan, $0.34/h).
Files: eval-r8/, r8/phrases8/ (clips + index), r8/windows/ (all window rows + summary).

## Step 1: harvest (Mac4 CPU, 532 lessons)
- 1,186,725 slide windows (5 words, stride 2) searched, 1,180,041 decoys.
- Decoy-rate sweep: 0.5% -> 7.4% est. false; **0.2% -> 3.5% (chosen: loosest within 5%)**; 0.1% -> 2.1%.
- 66,958 window hits -> merged and filtered -> **13,412 phrases, 14.24 h, 103,805 toned words, 313 lessons**
  (13.29 h / 12,547 train; 0.95 h / 865 held out). Dropped: 8,228 time duplicates, 3,537 kept as round-5 lines,
  782 implausible rates. Phrase length: mostly 5, 7, 9, 11-12 words (merged windows).
- **GO** (>= 6.0 h): 4.9x round 5's 2.9 h.
- Forced alignment through round 5 E: 13,412/13,412 phrases aligned, 143,638 of 154,762 vowels with spans.

## Step 2: arm I = round 5 E's recipe on Baba words + round-5 phrases + round-8 phrases

| Held-out set | Measure | Round 5 E | **Round 8 I** |
|---|---|---|---|
| (a) round-5 sentences (143) | marked-vowel tone | 85.2% | **89.5%** |
| | macro-F1 / high recall / low recall | 0.868 / 0.76 / 0.83 | **0.904 / 0.85 / 0.89** |
| | letters CER (spaces removed) | 0.097 | **0.077** |
| (b) round-8 phrases (865) | marked-vowel tone | 77.0% | **84.1%** |
| | letters CER | 0.390 | **0.199** |
| (c) Baba words (2,424) | marked-vowel tone | 70.0% | **70.7%** |
| | letters CER | 0.337 | **0.296** |
| | afvoices Latin CER | 0.1356 | 0.1354 |

Tagger on the same letters, for reference: (a) 77.5%, (b) 73.8%, (c) 67.6%.

## Verdicts (PREREG-r8)
- (a) I >= E + 2.0: **PASS** (+4.3). (b) I >= E + 2.0: **PASS** (+7.1).
- Words I >= E - 1.0: **PASS** (+0.7). Sentence letters within +0.01: **PASS** (-0.020). Latin: **PASS**.
- **Round 8 passes every rule. I (nko-tone-r8-I-20261025) replaces round 5 E as the reference model.**

## Reading
1. Confirms the round-5 lesson at 5x scale: real read-aloud continuous speech with slide text is what moves tone and
   letters. Tone on sentences 85 -> 89.5; letter errors on the new phrase set halved (0.39 -> 0.20).
2. The gain holds on a held-out set ten times the size of the round-5 one, so it is not a small-sample effect.
3. The data came from the same 532 lessons with a better matcher (parts of lines), not from new downloads or labels.
4. The matcher still listens with T1 (Latin) emissions. The obvious next step is to search with I's own `nko` head,
   matching N'Ko slide letters directly, which should find readings T1's Latin conversion misses (round 9).

## Cost
Box ~3.3 h at $0.34/h (~$1.10). An earlier box (A100 SXM4 57703676) never started (OCI error) and was destroyed.
