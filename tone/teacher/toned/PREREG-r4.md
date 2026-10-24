# Round 4: recover the dropped words, faster recipe. Pre-registration (2026-10-24 12:10Z, before any round-4 number)

Round 3 (RESULTS-r3.md) passed the tone claim with arm A: per-vowel classifier, no F0 input, 68.3% aligned-vowel
tone accuracy on marked held-out words (tagger 64.0%, CTC marks 62.8%). Round 4 keeps that model and changes two
things, both fixed here.

## Changes from round 3 arm A
1. **Words with an unvoiced vowel are kept.** build_r3 dropped 8,097 of 34,463 hits (23%) because the E2t/E2t2
   pass had skipped a vowel it found unvoiced. build_r4 keeps them: the skipped vowel gets class -1 (no span), and
   -1 is ignored by the tone loss and by every tone metric. The letters still train on the whole word. Rare marks
   (rising, combined; 118 words in round 3) are also kept with class -1 instead of dropping the word. The clip is
   cut from the present vowels' span, extended 0.15 s on an edge whose vowel is missing. Same lesson split
   (sha256(id)[0] % 10 == 0 held out), so the held-out set grows; round 3 arm A is re-scored on the new held-out set.
2. **Withdrawn.** The recipe is round 3 arm A's exactly: gradient checkpointing on, batch 100 s, 4,000 steps,
   lr 2e-5 / 2e-4, warmup 200, init from the round-2 checkpoint, class weights (inverse frequency ^ 0.5 over the
   present training vowels), augmentation without speed change, anchor mix 50/50 by seconds, last checkpoint scored.
   History, all before any round-4 number: the first version (300 s batches, 1,350 steps, lr x sqrt(3), no
   checkpointing) ran out of memory on the 93 GB H100 NVL at the first step (12:33Z, train_r4.oom.log); the second
   (100 s batches, no checkpointing) ran out at step ~60 on a long batch after peaking at 79 GB (12:37Z,
   train_r4.oom2.log). So the only change that can move the numbers is change 1, the recovered words; the "faster
   recipe" question is parked for a card with more memory.

Data as built (build_r4.py, 12:22Z, before any training): 33,789 hits (31,365 train from 282 lessons, 2,424 held out
from 27), 6.5 h; 7,541 words recovered vs round 3; 3,543 words carry at least one class -1 vowel (3,425 training
vowels ignored); 674 hits dropped because an E2t vowel index exceeded the word's TBU count. Train vowels: none 53,237 /
high 8,787 / low 16,571 / elided 9,915.

## Pass rules (held-out round-4 hits, tight clips, the model's own letters)
- Tone claim as PREREG-r3 rule 2: on marked words, aligned-vowel tone accuracy > the text tagger on the same letters
  AND > the model's own CTC marks.
- Against round 3: round 4 >= round 3 arm A - 1.0 point on marked-word accuracy, both scored on the round-4 held-out
  set (same clips). A drop beyond 1 point means the recovered words or the recipe hurt; a gain under 2 points is
  within noise (one seed each) and is reported as "no change".
- No regression: untoned CER within +0.02 of round 3 arm A on the same clips; afvoices test Latin CER within +0.5 pt.

## Secondary (reported, not judged)
Per-class recall, macro-F1, oracle spans, round-2 continuity metrics, wall time and cost (the point of change 2).

## Not claimed
Single speaker. About 5% wrong-word hits and moderate mark-pitch agreement (E2t2 AUC 0.66) cap every system.
