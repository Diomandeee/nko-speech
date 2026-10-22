---
status: current
describes: [labels/nko_lexicon.py]
verified_commit: 7360531
owner_lane: nko-speech-ondevice-rebuild
---

# R1 findings: what written N'Ko actually looks like (2026-10-22)

Source of truth: N'Ko Wikipedia (`nqowiki-latest-pages-articles.xml.bz2`, sha256 7ec51004…, 2,103,901 bytes, fetched
2026-10-22): 897,753 N'Ko-script tokens, 62,827 types.

## Both of our reference conventions are letter-by-letter transliterations, not N'Ko orthography

| Feature | Wikipedia (real N'Ko) | af refs | bam refs |
|---|---|---|---|
| nasal vowel, *kan* | ߞߊ߲ (nasalization mark), 1,678x | ߞߊߣ (8x in wiki) | ߞߊߒ (0x) |
| *n* before a vowel, *ni* | ߣߌ | ߣߌ | ߒߌ (0x) |
| identical vowels in successive syllables, *bolo* | elided: ߓߟߏ | ߓߏߟߏ | ߓߏߟߏ |
| intervocalic *g* between identical vowels, *sigi*, *dugu* | long vowel: ߛߌ߰, ߘߎ߱ | letters | letters |
| plural, *denw*, *ninnu* | separate word: ߘߋ߲ ߠߎ߬ | attached | attached |
| tone | marked on 79.7% of tokens (21 marks per 100 letters) | none | none |

The old `nko.transliterate` engine (Mac5 `~/Desktop/Desktop - Mac5/NKo`) emits the af vowel 4-cycle (ɛ→ߐ, o→ߋ, ɔ→ߏ):
it agrees with af rows at 1.30 CER and disagrees with standard rows at 28.70 CER, and leaves Latin `g` unconverted.
It is the likely origin of the af swap. Not reused.

## Attested lexicon (`nko_lexicon.py`)

Each Wikipedia word is read back to untoned Latin (long tones double the vowel, ߲ = n, ߜ߭ = g while plain ߜ = gb,
elided vowels restored from the next syllable). 33,677 Latin keys.

Coverage of the afvoices + bam Latin corpus (2,765,362 tokens): 89.0% of tokens, 14.5% of types, after the Latin-side
rules (VgV -> long vowel, plural split). Uncovered words are everyday vocabulary Wikipedia does not use
(tigɛ, wuli, dimi, fini, segin...).

## Decision for the ASR target

- The model writes **untoned N'Ko in real orthography**. A rule converter (nasal mark, elision, long vowels, separate
  plural, ߜ߭ for g) produces it for every Latin label, and is validated against the attested lexicon with tones
  stripped before any training.
- **Tone is a separate layer** (R5), learned from Wikipedia's toned text and checked against pitch. Labels never mix
  toned and untoned words.
- Frequent function words have several written forms (ka 19, la 18, ni 18): that is tone and elision with the next
  word (ߞߵߊ߬ = ka + a), which the tone layer and a word-joining rule have to own.

Next: `labels/latin_to_nko.py` (rules), its agreement with the lexicon, then N'Ko references for the eval sets.

## Converter (`latin_to_nko.py`)

Rules alone agree with the canonicalized attested spelling on **94.05%** of 811,951 attested word tokens (validate
subcommand). The remaining top mismatches are context words (na/nu/ne after a nasal, handled in sentence conversion)
and morphological ߣ/ߠ choices in -nnɛn words. Conversion uses the attested canonical form first when Wikipedia agrees
with itself (>= 80% of a word's tokens, 3+ letters), rules otherwise.

Fixes on 2026-10-22 (R1-d):
- Output is NFC, so the nasal mark (combining class 220) always precedes ߯ (230): one target form for long nasal vowels,
  the same as `tone/tone_tier.py`'s segment tier (which matches `canonical_nko` on 99.84% of Wikipedia tokens).
- The attested lookup tries both the Latin word and its VgV-collapsed key and keeps the better-attested one. Before,
  *mɔgɔ* took a rare literal-g spelling (key mɔgɔ, 18 tokens) over the common long vowel ߡߐ߰ (key mɔɔ, 3,425 tokens).
  Rule agreement is unchanged at 94.05%; the lexicon now moves eval references by 0.27% (tune) and 0.12% (dev) CER
  off pure rules, against 1.16% and 0.91% before.
