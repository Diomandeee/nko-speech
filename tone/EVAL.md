---
status: current
describes: [tone/tone_tier.py, tone/tagger.py, tone/pitch_evidence.py, tone/ocr/ocr.py]
owner_lane: nko-speech-ondevice-rebuild
---

# Tone evaluation: definitions (written 2026-10-22, before any tagger or pitch number was produced)

There is no tone benchmark for Manding speech, so this file defines ours. Nothing here uses human annotation.

## The unit and the labels

Written N'Ko is split into two tiers by `tone/tone_tier.py`, losslessly (`compose(decompose(w)) == w` for 99.92% of
N'Ko Wikipedia word tokens and 99.95 to 100% of every nicolingua file; the residue is source typos such as doubled marks).

- **Segment tier**: what the CTC model emits. Letters, the nasalization mark ߲, one neutral length mark ߯ on long
  vowels, consonant dots (ߜ߭ = g), every vowel written in full. NFC. Identical to `labels/latin_to_nko.canonical_nko` on
  99.84% of Wikipedia tokens (same typo residue).
- **Tone tier**: one label per tone-bearing unit (TBU: a vowel letter or syllabic ߒ) of the segment tier:
  `none`, short `߫` high, `߬` low, `߭` rising; long `߮` descending, `߯` high, `߰` low, `߱` rising; `-` = vowel restored
  by the segment tier but elided in writing (gbarali). A short TBU can only take none/short/`-`; a long TBU only
  none/long. Rare combinations (with `߳`, or doubled marks) are kept verbatim as their own label.

**`none` is a class, not a default.** No source we could read settles what an unmarked vowel means, and writers leave
13 to 20% of words fully unmarked. E2 measures what `none` sounds like instead of assuming it.

## E1: text tone (tone tier from the segment tier, text only)

- Input: segment-tier text. Output: a label per TBU.
- Data (`tone/tagger.py splits`): train = the 2026-10-20 tagger's train split (N'Ko Wikipedia + OLDI seed + nicolingua
  prompt lines) + all nicolingua-0005 N'Ko files except the held-out Baba blocks. Two test sets:
  - **wiki**: the 2026-10-20 document-level test split (Wikipedia title / OLDI id / line hash buckets).
  - **baba**: Baba Mamadi Diané's own prose (nicolingua `baba_mamadi_diane_monolingual_001/002`, `parallel_002/003`),
    100-line blocks hashed 90/5/5, so neighbouring lines never straddle train and test.
  - Every dev/test line whose segment tier also occurs in train is removed.
- Metrics:
  - TBU error: share of TBUs whose label is wrong (all labels, `none` and `-` included).
  - Marked-TBU error: the same over TBUs whose gold label is a written mark.
  - Elision error: over TBUs where gold or prediction is `-`.
  - Word accuracy: the recomposed written word equals the gold written word exactly.
  - Ambiguous-word accuracy: the same over words whose segment form has two or more written forms in train.
- Baselines, same splits: no marks; majority label per (TBU letter, nasal, long); word lexicon (most frequent written
  form of each segment word in train, majority fallback).

## E2: is the text tone tier audible in our speech? (first-principles gate)

- Sets: afvoices tune (1,114 clips) and kunkado-test dev (600 clips), the pilot's held-out sets, human Latin labels.
- Per clip: Latin reference -> segment tier word by word -> tagger label + probability per TBU (text only); CTC Viterbi
  alignment of the Latin reference on T1's log-probs (40 ms frames) gives each TBU its syllable span, from the onset to the next
  syllable onset; Praat F0 (10 ms) in semitones re the clip median with the clip's linear declination removed; the TBU
  value is the mean over its voiced frames (at least 2).
- Metrics: AUC of TBU F0 for tagger-high (`߫` `߯`) vs tagger-low (`߬` `߰`) at confidence 0, 0.8 and 0.95, with a 95%
  bootstrap CI over clips and a within-clip label-shuffle control; contrast accuracy over adjacent confident high/low
  TBU pairs (does F0 move the predicted way; declination-free; chance 50%); mean F0 per label, `none` included.
- **Pass**: AUC >= 0.65 at confidence 0.8 on both sets, shuffle control within 0.03 of 0.5, contrast accuracy >= 60%.
  Fail means text-predicted tone is not demonstrable in our audio yet: the tone tier then stays text-only and the
  number is published as is.
- Known limits: the reference is human, but the tone labels come from a text model; Bambara (our audio) and the
  Maninka-leaning written N'Ko differ in some lexical tones; CTC spans are peaky (±1 frame); F0 octave errors are cut
  at ±12 semitones.

## E2b: next E2 round (pre-registered 2026-10-22, after the first E2 failed; see tone/R1-TONE-REPORT.md)

Same measurement as E2 with three changes, fixed before any E2b number exists:
- High = `߫` `߯` **or unmarked** (the first round's exploratory finding: unmarked TBUs pitch like high). Low unchanged.
- Spans from an aligner at 20 ms or finer (or the R2 winner's own CTC alignments), not T1's 40 ms frames.
- Sets: tune and dev as before, plus a Maninka read-speech set once an N'Ko head can align it.
Pass rule unchanged: AUC >= 0.65 at confidence 0.8 on tune and dev, shuffle within 0.03 of 0.5, contrast >= 60%.
Aligner chosen 2026-10-23, before any E2b number: MMS_FA (torchaudio, wav2vec2, 20 ms frames, 27 romanized letters),
the Latin reference mapped one letter to one label (ɛ→e, ɔ→o, ɲ→n, ŋ→n) so TBU character indices are unchanged.

## E2t: E2b on the teacher's own marks (pre-registered 2026-10-23, before any number)

The same question asked where the tone labels are a witness instead of a model: Baba's written marks on his slides
(OCR conf >= 0.9) against his own voice saying those words (`tone/teacher/R1-TEACHER-ALIGN-REPORT.md`).
- Tokens: slide-word hits of `tone/teacher/spot.py` (score >= the decoy threshold) whose Latin spelling has 5 or more
  letters (about 95% precision by the decoy estimate), one per (lesson, word, start time).
- Labels: the written word's tone tier (`tone/tone_tier.decompose`), no tagger. High = `߫` `߯` or unmarked, low = `߬`
  `߰`. Rising, descending and elided TBUs get per-label means only. Words whose Latin TBUs do not match the segment
  tier are skipped and counted.
- Alignment: MMS_FA log-probs over the hit's span widened by 0.5 s each side; free-start, free-end CTC Viterbi of the
  hit's Latin spelling (same letter mapping as E2b). TBU span: its syllable onset to the next syllable onset in the
  word; the last TBU ends 80 ms after its last aligned frame; every span is capped at 0.5 s.
- F0: Praat autocorrelation (10 ms, 60 to 450 Hz), semitones re the median voiced F0 of the hit's span widened by 3 s
  each side, that context's linear trend removed, octave jumps (>12 st) cut; a TBU needs 2 voiced frames.
- Metrics: as E2, with "utterance" = one hit: AUC high vs low, bootstrap 95% CI over lessons, within-hit label
  shuffle, contrast accuracy over adjacent high/low TBU pairs inside a word.
- Replication: lessons split in two halves by the parity of the first byte of sha256(lesson id).
- **Pass**: AUC >= 0.65 in both halves, shuffle within 0.03 of 0.5, contrast accuracy >= 60% in both halves.
- Known limits: about 1 hit in 20 is not the word; OCR marks agree with a second reader 91% of the time; Baba may say
  a word in citation form or inside a phrase; MMS_FA was not trained on Manding.

## E2t2: E2t with a cross-word null, on lessons not yet seen (pre-registered 2026-10-23, after E2t, before any E2t2 number)

Why: in E2t an "utterance" is one word, so the within-hit shuffle keeps each word's mix of labels, and a word made of
low syllables stays low as a whole. That control therefore carries word-level tone and cannot sit at 0.5 even when
the marks are right. It is replaced, not loosened:
- **Cross-word null**: each hit takes the label sequence of a random hit of a different written word with the same
  number of TBUs (20 draws, seed 0); AUC and contrast accuracy recomputed. If the marks did not describe these words'
  pitch, the true labels would do no better than another word's labels.
- **Data**: only Baba lessons first downloaded on 2026-10-23 (lane `baba-raw-v2`), after OCR v2, slide times, T1
  emissions and spot.py exactly as for the first 135. No number from these lessons exists at the time of writing.
- Everything else as E2t (tokens, labels, aligner, spans, F0, two halves by sha256 parity).
- **Pass**: in both halves, AUC >= 0.65, cross-word null AUC within 0.03 of 0.5, contrast accuracy >= 60%.

## E3: speech tone test set (built only if E2 passes and the OCR gate passes)

Baba lesson speech tokens where three independent readers agree on the tone of a word: slide OCR (`tone/ocr`), the text
tagger, and pitch over the aligned span. Metrics on admitted tokens: toned N'Ko CER and TBU error. The README of the set
must state that agreement selects easy tokens and that no human checked them.

## OCR gate (R1-c)

`tone/ocr/ocr.py` is trained only on synthetic lines rendered from our toned text. Measured: CER, base-letter CER and
mark-sequence error on (a) held-out synthetic lines, (b) koussedia/nko-ocr-dataset (GPL-3.0, synthetic, includes a font
we never train on), (c) Baba lesson frames: share of OCR'd words found in the toned written lexicon. **Gate for E3**:
lexicon hit rate >= 80% on lesson frames and a second reader agreeing on >= 80% of tone labels.
