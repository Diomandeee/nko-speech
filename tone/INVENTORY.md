---
status: current
describes: [tone/tone_tier.py, tone/tagger.py]
owner_lane: nko-speech-ondevice-rebuild
---

# Tone data inventory (measured 2026-10-22 on Mac4)

Every number below comes from `tone/tone_tier.py inventory` (raw output: `tone/results/inventory.json`). A word is a
whitespace token with at least one TBU; TBU = vowel letter or syllabic ߒ of the segment tier (see `tone/EVAL.md`).

## Toned written N'Ko we hold

| Source | Lines | Words | TBUs | Written TBUs marked % | Words with no mark % | Elided TBUs % | Round-trip % |
|---|---|---|---|---|---|---|---|
| N'Ko Wikipedia (word counts, nqowiki-20261022) | - | 852,416 | 1,564,150 | 62.01 | 16.88 | 9.41 | 99.92 |
| 2026-10-20 tagger split v1, train | 27,916 | 909,652 | 1,652,245 | 63.02 | 15.78 | 9.00 | 99.94 |
| split v1, dev | 1,334 | 53,560 | 97,870 | 62.48 | 15.78 | 9.04 | 99.95 |
| split v1, test | 1,383 | 39,599 | 72,614 | 63.06 | 15.64 | 9.11 | 99.96 |
| nicolingua Baba monolingual 001 | 10,195 | 389,503 | 626,253 | 68.99 | 13.68 | 7.17 | 100.00 |
| nicolingua Baba monolingual 002 | 44,604 | 778,794 | 1,334,666 | 61.92 | 20.25 | 8.37 | 100.00 |
| nicolingua Baba parallel 001 (dictionary, one word per line) | 37,894 | 40,288 | 144,037 | 40.74 | 33.21 | 12.90 | 100.00 |
| nicolingua Baba parallel 002 | 6,236 | 164,137 | 257,821 | 69.45 | 13.33 | 6.10 | 100.00 |
| nicolingua Baba parallel 003 | 21,590 | 153,836 | 241,662 | 69.30 | 13.52 | 6.21 | 100.00 |
| nicolingua Baba parallel 004 (dictionary-like) | 36,211 | 110,478 | 282,970 | 47.69 | 26.47 | 11.85 | 99.99 |
| nicolingua Conde monolingual 001 | 134,000 | 1,854,085 | 3,039,490 | 66.12 | 16.31 | 7.99 | 99.97 |
| nicolingua other parallel files (Djibrila 3, Kalo Mory 3, Conde 4, Cisse 2; 12 files) | 28,919 | 173,102 | 279,523 | 25.45 to 72.69 | 15.29 to 49.69 | 5.61 to 11.00 | 99.95 to 100 |

Label histogram, N'Ko Wikipedia TBUs: none 538,286; ߬ short low 466,161; ߫ short high 322,984; elided 147,215;
߯ long high 32,609; ߰ long low 27,147; ߮ long descending 17,033; ߭ short rising 7,203; ߱ long rising 3,150; ߳ 725.

What this says:
- The two-tier split is lossless: written N'Ko is recovered exactly from (segment tier, tone tier) for 99.92% of
  Wikipedia tokens and 99.95 to 100% of everything else. The residue is typos (doubled marks).
- Writers mark about 62 to 69% of written TBUs in prose and leave 13 to 20% of words fully unmarked. Dictionaries mark
  far less. `none` is therefore the most frequent label and has to be learned and measured, not assumed.
- Short tones dominate (low > high); long tones are about 5% of TBUs, rising tones under 1%.
- About 9% of TBUs are gbarali vowels: written N'Ko drops them, the segment tier restores them, the tone tier puts
  them back as `-`.

## Sources and licences

| Source | Where | Licence | Notes |
|---|---|---|---|
| N'Ko Wikipedia dump 2026-10-22 | GCS `datasets/nqowiki-20261022`, manifest | CC BY-SA 4.0 | word counts and lexicon also in GCS |
| nicolingua-0005 (19 `.nqo_Nkoo` files, commit 247e3677) | Mac4 `~/Developer/nko-speech-work/nicolingua`, GCS + manifest | CC BY-SA 4.0 | 12 MB of Baba's own writing |
| 2026-10-20 tagger split v1 (train/dev/test.txt) | Mac4 `~/Developer/nko-tone/data`, GCS + manifest | derived (Wikipedia, OLDI seed, nicolingua prompts) | its raw source jsonl files are gone; the split files survive with sha256 |
| UD_Bambara-CRB | not downloaded | CC BY-SA 4.0 | toned lemmas only, 13.8k tokens; candidate toned-Latin check |
| CBR / CMR tonalized corpora | not reachable | unknown | search-only, site refused connections 2026-10-22 |
| sudoping01/nko-asr, nko-tts (HF) | gated | unknown | the only possible toned audio-paired N'Ko; needs Mohamed's access request |

No audio-paired toned N'Ko exists in anything we can read. E2 (`tone/EVAL.md`) is how tone meets audio without it.
