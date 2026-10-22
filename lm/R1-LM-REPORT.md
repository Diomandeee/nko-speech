---
status: current
describes: [labels/convert_corpus.py, lm/build_nko_lm.py]
owner_lane: nko-speech-ondevice-rebuild
---

# R1-d: canonical N'Ko training text and N'Ko word LMs (2026-10-22, Mac4)

## Every Latin label source, converted (`labels/convert_corpus.py`, raw: `lm/results/nko_corpus.stats.json`)

| Source | Rows | Kept | Leak-dropped | Words | Words with an attested Wikipedia spelling |
|---|---|---|---|---|---|
| afvoices human-corrected + bam-asr-early (290k pairs minus validation) | 262,423 | 257,055 | 4,425 | 2,206,640 | 34.07% |
| kunkado human-reviewed train | 21,821 | 20,354 | 293 | 223,352 | 33.01% |
| jeli-asr-rmai train | 1,495 | 1,466 | 29 | 27,762 | 32.65% |
| T1 semi (agreement-filtered) | 29,204 | 28,839 | 365 | 355,062 | 33.76% |

- 307,714 sentences, 2.81M words, in GCS as `nko-corpus-canonical-20261022`.
- The other two thirds of words take the converter's rules, which agree with attested spellings 94.05% of the time
  (`labels/R1-FINDINGS.md`). Attested lookup is limited to 3+ letter words that Wikipedia spells consistently.
- **Leakage found and removed**: 4,425 afvoices sentences share a word 5-gram with the tune, dev or benchmark-D
  references. afvoices reuses prompts across speakers. The pilot's Latin LMs filtered only benchmark D and never the
  290k pairs, so their tune numbers had some prompt overlap. Every N'Ko LM here is guarded against tune, dev and D.

## N'Ko word LMs (`lm/build_nko_lm.py`, raw: `lm/results/nko_lm_report.json`)

KN3 interpolated Kneser-Ney word trigram (`lm/lm_decode.py`, unchanged), over segment-tier N'Ko.

| LM | Words | Vocab | Trigrams | tune ppl | tune OOV | dev ppl | dev OOV |
|---|---|---|---|---|---|---|---|
| conv: the converted conversational corpus | 2,856,994 | 53,957 | 1,280,840 | **93.71** | 1.00% | **170.29** | 1.91% |
| wide: conv + Wikipedia + nicolingua (segment tier) | 7,275,689 | 175,538 | 3,628,989 | 120.64 | 0.95% | 220.32 | 1.63% |

- **conv wins on both sets.** Adding 4.4M words of formal written N'Ko barely moves OOV (1.00 to 0.95 on tune) and raises
  perplexity by about 30%. Same lesson as the benchmark word LM: an LM must match the register it serves.
- conv is the decoding LM for R2. wide stays in GCS as the comparison point; its written text is still where the
  tone tier learns.
- `lm_decode.norm_text` must never touch N'Ko: it keeps only `\w` characters and would delete ߲ and ߯ (combining
  marks). The builder bypasses it.
- Perplexity is a proxy. Decoding gains (WER/CER with beam search) are measured in R2, once a model emits N'Ko.

Measured on commit e0ed15a + this branch, Mac4, inputs pinned in `artifacts/manifest.json`.
