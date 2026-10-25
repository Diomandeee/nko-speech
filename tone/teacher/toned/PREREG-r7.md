# Round 7: multi-speaker self-training on Djoko. Pre-registration (2026-10-25 10:20Z, before any number)

Why: the Djoko pilot (RESULTS-djoko.md) showed letters transfer to Djoko's voices with a modest drop, and left tone on
Djoko unproven (pitch agreement 57.0% vs Baba 56.6%, both near chance). Mohamed chose to stay label-free: train a
multi-speaker round on filtered Djoko pseudo-labels.

## Episode pools (fixed now, by sha256 of the video id; lists in r7_djoko_pool.txt / r7_djoko_eval.txt)
- Held-out bucket: byte 0 % 10 == 0 (103 episodes). Never decoded for training.
- **Djoko eval set**: the first 12 held-out episodes by sorted sha256 hex.
- **Train pool**: byte 0 % 10 != 0 and byte 2 % 4 == 0 (a quarter of the rest), minus the 10 pilot episodes: 244 episodes.
- Audio from the private HF dataset Diomande/nko-djoko-baba-audio-private, fetched to Mac4 and shipped to the box
  (no HF token on the box; no new YouTube downloads).

## Pseudo-labels
selftrain_decode.py as in phase 6b (round 5 E, 20 s windows, pause splits, 2-12 s segments with >= 3 words), with two
of its three filters: **lexicon** (>= 80% of words in the written lexicon) and **confidence** (mean vowel class prob
>= 0.80, mean letter prob >= 0.70). **The pitch filter is dropped**, so that pitch agreement on held-out Djoko stays an
outcome the selection did not optimize. Pitch agreement of every candidate is still recorded.

## Arms (round 5 E recipe: init round-2 checkpoint, context layer, 4000 steps, 100 s batches, checkpointing on)
- **H**: Baba words + Baba phrases + Djoko pseudo-phrases (at most half of the teacher seconds per batch, as 6b).
- **G**: as H with every pseudo-phrase's tone classes shuffled among its own vowels (letters unchanged).
Reference: round 5 E.

## Pass rules
1. **Djoko tone (primary, independent of selection)**: on the 12 held-out Djoko episodes, pitch agreement of high/low
   marks (PREREG-djoko definition) H >= E + 2.0 points AND H >= G + 1.0.
2. **Baba no regression**: marked-vowel tone on the Baba held-out words and sentences H >= E - 1.0 on each; Baba
   sentence letters CER (spaces removed) within +0.01 of E. Latin CER within +0.5 pt.
3. Reported, flagged as not independent (both filters select for them): Djoko lexicon rate and nko/latin letter
   consistency on the eval episodes; words per minute; low-confidence share.

## Not claimed
Pitch agreement is a weak proxy (Baba's own free-speech marks reach only 56.6%); a pass means marks move with pitch more
on new voices, not that they are correct. Training on the model's own output can entrench its errors; G separates the
marks' contribution from the audio's.
