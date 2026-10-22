---
status: current
describes: [tone/ocr/ocr.py, tone/ocr/second_reader.py, tone/ocr/results/]
owner_lane: nko-speech-ondevice-rebuild
---

# R1-c: N'Ko OCR of Baba's lesson slides (2026-10-22)

Gate definition: tone/EVAL.md, "OCR gate (R1-c)", written before these numbers. **Result: the gate passes, the lexicon
half only just.** Lexicon hit rate 80.22% (gate 80%, the 95% interval reaches below it) and second-reader agreement
on marked tone 91.35% (gate 80%).

## What was trained

`tone/ocr/ocr.py`: CRNN + BiLSTM + CTC, 4.3M parameters, input line images reversed so N'Ko reads left to right.
Training data is only synthetic: 120,000 lines rendered from `tone-data/train.txt` (the tagger's train split, so no
test text) in Noto Sans NKo, Noto Sans NKo Unjoined (weights 400/550/700) and Conakry, with size, blur, noise and
background variation. 12,000 steps on Mac4 CPU (3 threads, 2 h 07 min). Checkpoint: manifest `nko-ocr-crnn-20261022`
(sha256 543a1b36..., 17,372,839 B).

## Measured

CER counts every character; base CER ignores tone/nasal marks; mark-sequence error compares only the mark sequence.

| Set | Lines | CER | Base CER | Mark-seq err |
|---|---|---|---|---|
| Held-out synthetic, step 2000 | 1,000 | 4.0 | | 1.54 |
| Held-out synthetic, step 12000 (final) | 1,000 | 1.73 | 2.10 | 0.48 |
| koussedia v0 (clean), N'Ko-only lines, step 2000 | 560 | 7.16 | | 15.85 |
| koussedia v0 (clean), final | 560 | 6.91 | 3.94 | 17.06 |
| koussedia v1 (noisy), step 2000 | 560 | 12.2 | | 25.07 |
| koussedia v1 (noisy), final | 560 | 10.04 | 6.79 | 21.26 |

koussedia/nko-ocr-dataset (GPL-3.0, @59f24828) is used for evaluation only; it includes a font we never train on.
"N'Ko-only" keeps lines with at least 90% N'Ko characters (its mixed Latin/French lines are out of scope).

**The mark errors on koussedia are mostly a dropped nasal mark ߲** (e.g. ߛߊ߲ߞߊߟߏ read as ߛߊߞߊߟߏ, ߝߋ߲ as ߝߋ).
Base letters keep improving with training while the koussedia mark error got worse on the clean set (15.85 to 17.06):
the model learns where our three fonts place ߲ and does not transfer to an unseen font. Fix for the next round: more
fonts and stronger geometric jitter on the mark layer, not more steps.

### Baba lesson 1zNue0VHJJk (his PDF textbook on screen)

68 frames (1 per 10 s, de-duplicated), page region 300,165-1000,680, lines found by projection profile
(`find_lines`), 368 line boxes.

- **Lexicon hit rate: 653 of 814 OCR'd N'Ko words (80.22%)** are in the 189,237-type toned written lexicon
  (Wikipedia + nicolingua, NFC, apostrophes removed). Binomial 95% interval about 77.5 to 83.0, and words cluster by
  line, so the real interval is wider. The step-2000 checkpoint gave 79.58% on 1,141 words; the word count fell
  because the final model splits fewer words in two.
- The lexicon is written prose; the lesson also shows syllable tables (ߓߊ ߓߋ ߓߌ ...) and isolated letters, which
  hit or miss for reasons unrelated to OCR quality. The hit rate is a floor on reading quality, not a CER.

### Second reader

Plan: Gemini over the same crops. On 2026-10-22 the GOOGLE_API_KEY is on the free tier (20 requests per model per
day) and every model was exhausted; the OPENAI_API_KEY in the Mac1 environment is rejected as invalid. The second
reader was therefore a Claude subagent (Opus 5.5) given only the 120 sampled crops (`random.Random(0).sample` over
lines with words, the same sampler as `second_reader.py`) and a transcription instruction; it never saw the OCR
output. Score: `results/reader2_score.json`. The line-level files (`slides_final.jsonl`, `reader2_sample.jsonl`
crop -> frame, box, `reader2_claude.jsonl` its readings, `train_heldout.log`) are in GCS, manifest
`nko-ocr-gate-20261022` (one tar; `scripts/fetch-artifacts.sh nko-ocr-gate-20261022`, then untar into
`tone/ocr/results/`).

- 17 of 120 crops came back empty (lines cut at the frame edge, a video-call screenshot too small to read).
- 307 OCR words on the 103 legible crops; 77.52% have an identical segment tier in both readings (letters, nasal,
  length), 381 TBUs compared.
- **Marked tone agreement: 95 of 104 TBUs (91.35%)** where at least one reader sees a tone mark. All-TBU agreement is
  97.64% but 260 of the 381 are unmarked in both, so that number is not the gate.
- Disagreements: ߮ vs ߯ 4 (long descending vs long high: one stroke apart), none vs ߫ 3, ߭ vs ߫ 1, ߮ vs ߱ 1.

Biases, stated: agreement is computed only on words both readers segment identically, which selects the easier
words; the second reader is a language model that may share expectations about likely spellings; 120 lines from one
lesson. No human checked any of it.

## What this enables

Per tone/EVAL.md, E3 (the speech tone test set from Baba's lessons) needs this gate **and** E2. See
`tone/R1-TONE-REPORT.md` for E2.

## Reproduce

```
python3 tone/ocr/ocr.py eval   --ckpt ocr.pt --gt-dir ocr-data/split_v0 --out ocr_eval_koussedia_v0.json
python3 tone/ocr/ocr.py frames --ckpt ocr.pt --frames baba/1zNue0VHJJk/f10/*.png --lexicon written_lexicon.txt --out slides_final.jsonl
python3 tone/ocr/second_reader.py --score --slides tone/ocr/results/slides_final.jsonl --out tone/ocr/results/reader2_claude.jsonl
```

Measured on Mac4 with `tone/ocr/ocr.py` at 667ef89 (sha256 68423a0c...), checkpoint `nko-ocr-crnn-20261022`.
