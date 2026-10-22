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

## E3: speech tone test set (built only if E2 passes and the OCR gate passes)

Baba lesson speech tokens where three independent readers agree on the tone of a word: slide OCR (`tone/ocr`), the text
tagger, and pitch over the aligned span. Metrics on admitted tokens: toned N'Ko CER and TBU error. The README of the set
must state that agreement selects easy tokens and that no human checked them.

## OCR gate (R1-c)

`tone/ocr/ocr.py` is trained only on synthetic lines rendered from our toned text. Measured: CER, base-letter CER and
mark-sequence error on (a) held-out synthetic lines, (b) koussedia/nko-ocr-dataset (GPL-3.0, synthetic, includes a font
we never train on), (c) Baba lesson frames: share of OCR'd words found in the toned written lexicon. **Gate for E3**:
lexicon hit rate >= 80% on lesson frames and a second reader agreeing on >= 80% of tone labels.
