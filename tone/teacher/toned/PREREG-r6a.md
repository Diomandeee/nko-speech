# Phase 6a: one decoder for letters and marks. Pre-registration (2026-10-24 18:20Z, before any number)

Model: round 5 arm E (nko-tone-r5-E-20261024), unchanged. This phase changes only how its outputs are decoded.

## Decoder
1. **Letters**: CTC prefix beam search (width 16) over the `nko` head's log-probs with shallow fusion of an N'Ko
   character n-gram LM over **letters only**: score = log P_ctc + alpha * log P_lm(letters) + beta * (number of
   characters). Tone marks pass through the beam on their acoustic score alone (the LM neither scores them nor sees
   them in its context), because marks are the classifier's decision in step 2. Amended 18:25Z, before any number: the
   first draft said a toned-character LM; a synthetic check showed it pulls marks toward text frequencies against the
   audio. The LM is an order-6 absolute-discount interpolated character model trained on the nicolingua-0005-nqo N'Ko
   text (21 files, 2026-10-22 snapshot; `nicolingua/`) plus the 189K forms of `written_lexicon.txt` (each once), marks
   removed, text normalised with tone_tier.written_norm per word, words separated by a space. Held-out lessons' slide
   text is NOT in either source by construction (they are external corpora), but the Baba writings in nicolingua may
   overlap his slide sentences in content; this is Baba-domain text and is declared as such.
2. **Marks**: the beam's best string is force-aligned to the `nko` log-probs (pitch_evidence.ctc_align), its vowel
   spans are derived as at test time today (spans_from_chars), and the classifier (with E's context layer) predicts the
   tone per vowel on those spans. Composed onto the beam's letters. This is the primary system ("lm+classifier").
3. Secondary systems reported on the same clips: the beam string's own marks ("lm marks"), the lexicon-only rescoring
   of round 4 (rescore_lexicon.py, alpha = 0), and E's greedy decode (today's reference numbers).

## Tuning and test split (fixed now)
Held-out lessons (the same 27 word lessons + 18 phrase lessons) are split into **dev** and **test** by lesson: within
each set, sort the held-out lessons by sha256(lesson id) hex and take the first 40% (11 word lessons, 7 phrase
lessons) as dev; the rest is test, scored once with the chosen pair. Grid: alpha in {0.3, 0.5, 0.8, 1.2, 1.6, 2.0},
beta in {0, 0.5, 1.0, 1.5}. The choice minimises the mean untoned CER (spaces removed) over dev words and dev phrases.
Amended 18:40Z before any test number: the first rule (byte 1 % 5 == 0) gave 62 dev words and 0 dev phrases (chance),
unusable for choosing a pair for both sets; and its grid's best alpha (1.2) sat on the grid edge, so the grid is
extended. The first rule's dev result is kept in eval-r6a/grid_dev_byte1.json for the record.

## Pass rules (test split, both sets)
- Untoned CER (spaces removed) better than E greedy by >= 0.010 on each set.
- Marked-vowel aligned tone accuracy not worse than E greedy by more than 0.5 point on each set.
- Toned word accuracy (exact written form, continuity metric) reported.

## Not claimed
The LM is Baba-domain text; a gain here is a gain on Baba's lessons. Decoding is ~10x slower than greedy; fine for
offline transcription, measured and reported.
