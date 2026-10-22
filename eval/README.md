---
status: current
describes: [eval/build_eval.py]
owner_lane: nko-speech-ondevice-rebuild
---

# N'Ko eval sets (R1-d)

Two held-out sets with human Latin labels, the same clip ids as the encoder pilot, so N'Ko numbers line up with every
Latin number the pilot published.

| Set | Clips | Source | Selection |
|---|---|---|---|
| tune | 1,114 | RobotsMali/afvoices `human-corrected` (rev 68f1d687) | every 5th id, `encoder-pilot/tune_ids.txt` |
| dev | 600 | RobotsMali/kunkado `human-reviewed/test-*` (rev be43c51b), never trained on | `dev_rows()` in the pilot: label filters, <= 16 s, no benchmark-D 5-gram, every k-th clip |

Files: `tune_nko.jsonl` and `dev_nko.jsonl`, stored in GCS (manifest names `nko-refs-tune-20261022`, `nko-refs-dev-20261022`;
`scripts/fetch-artifacts.sh` verifies sha256). Fields: `id`, `latin` (the human reference, pilot-normalized), `nko_canonical`, `nko_rules`, and for tune `nko_translit`.

- **`nko_canonical` is the reference.** It is `labels/latin_to_nko.convert` with the attested N'Ko Wikipedia spellings:
  untoned segment tier (nasal mark ߲, neutral length ߯, ߜ߭ for g, separate plural, full vowels), NFC. Every N'Ko CER and
  WER in this project is computed against it. Toned scoring uses `tone/EVAL.md`.
- `nko_rules` is the converter without the lexicon. It differs from the reference by 0.27% CER on tune (40 clips) and
  0.12% on dev (17 clips), so the reference is the converter's rules plus a light attested correction.
- `nko_translit` is the letter-by-letter N'Ko the pilot carried for afvoices. It is kept only to measure bias and is
  never scored against.

## The bias this replaces

Every N'Ko CER published before 2026-10-22 was computed against transliterated references, not N'Ko orthography:

- **The transliterated tune references differ from canonical N'Ko by 14.86% CER** (1,110 of 1,114 clips carry them).
  A model that wrote perfect N'Ko would have scored about 15 CER against them.
- The differences: nasal vowels written ߞߊߣ instead of ߞߊ߲; doubled letters for long vowels (ߡߐߜߐ for ߡߐ߯);
  attached plurals; glottal-stop artefacts; and, in the afvoices labels, e/ɛ/o/ɔ cycled (e→ߍ, ɛ→ߐ, o→ߋ, ɔ→ߏ), most likely
  produced by the old `nko.transliterate` engine (`labels/R1-FINDINGS.md`).
- No eval reference has tone. Tone is a separate tier with its own evaluation.

Rebuild: `python3 eval/build_eval.py --tune-index tune_index.jsonl --dev-refs dev_refs.jsonl --lexicon lexicon.json --out eval/`
(inputs: Mac4 `~/Developer/nko-encoder-pilot/lm/`, lexicon from GCS `datasets/nko-lexicon-20261022`). `stats.json` holds
the numbers above.
