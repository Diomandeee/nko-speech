---
status: current
describes: [tone/teacher/emit.py, tone/teacher/spot.py, tone/ocr/lesson_frames.sh, labels/latin_to_nko.py, lexicon/registry.py]
owner_lane: nko-speech-ondevice-rebuild
---

# Teacher line R1: where Baba says the words on his slides (2026-10-23)

PROGRAM.md line 1, next step after OCR v2: tie the toned words on each slide to the moment Baba speaks them. Rung:
measured, one model, one run, no human labels. Calibrated against decoys, not checked by a person.

## Pipeline

1. **Slide times.** `lesson_frames.sh <id> <dir> --times <audio_dir>` reruns the frame filter (one frame per 10 s,
   near-duplicates dropped) on each lesson video, records each kept frame's time, and checks that every re-made frame
   equals the PNG the OCR read (all 134 lessons: max mean pixel difference 0.0). A slide is on screen from its frame's
   time to the next frame's time. The audio stream is copied unchanged (`.mka`) so slide times and audio share one
   clock. The original extraction dropped the times; this pass recovers them without re-running OCR.
2. **Acoustic evidence.** `tone/teacher/emit.py` runs T1 (w2v-BERT 2.0, Bambara Latin CTC, `run_T1/final.pt` sha256
   0a4c0a09...) over every lesson in 24 s pieces on a 16 s hop, keeping each piece's middle: 40 ms frames of
   log-probs. 134 lessons, 109 h, on one rented RTX 3090 (8 workers, about 65 min; CPU on Mac4 runs 0.16 to 0.29x real
   time). T1 was trained on Bambara and Baba speaks Maninka; greedy output is readable Manding (`karamɔgɔ`, `o kɔfɛ`).
3. **Spotting.** `tone/teacher/spot.py`: each slide word (OCR conf >= 0.9) becomes its Latin spellings
   (`labels/latin_to_nko.nko_to_latin`, the inverse of the ASR target converter: length mark = VV or VgV, ߲ = n or
   assimilated) and is searched for in its slide's window widened by 5 s each side, with a free-start, free-end CTC
   Viterbi on log-probs normalised by each frame's best class. Score = mean shortfall per character; 0 is a perfect
   match. Words shorter than 4 Latin letters are skipped.
4. **Calibration.** The same window is searched for a decoy per slide word: a word from another lesson's slides, not
   on this slide, matched on Latin length. The threshold is the decoy 98th percentile (2% of decoys pass).

## Results

| | |
|---|---|
| Slide words searched | 457,256 (and 452,807 decoys) |
| Threshold (decoy 98th pct) | -0.269 |
| Slide words heard | 14.7% (decoys 2%) |
| Unique hits (word, lesson, time) | 43,380 in 115 lessons (median 344 per lesson) |
| Hits of 5+ Latin letters | 18,329, of 4,197 distinct toned forms; 12,428 carry a tone mark |
| Spike span | median 0.28 s |

By word length (decoy hits estimate false hits, since decoys match slide words in number and length):

| Latin letters | Slide words | Heard | Decoys heard | Est. precision |
|---|---|---|---|---|
| 4 | 224,810 | 38,306 | 7,541 | ~80% |
| 5 | 49,338 | 8,648 | 893 | ~90% |
| 6 | 87,477 | 11,708 | 476 | ~96% |
| 7 | 34,113 | 3,670 | 69 | ~98% |
| 8 | 30,483 | 3,032 | 57 | ~98% |
| 9+ | 31,035 | 1,767 | 23 | ~99% |

Reading: Baba says a measurable share of what his slides show, inside the slide's window, far above chance. Hits of
5+ letters are the usable set (about 95% precision). That is the raw material E3 lacked: a toned written word, from
the teacher, at a time in his own audio.

**Limits.**
- Precision is estimated from decoys; no person checked a hit.
- Common decoy words that Baba says anyway (fana, sɛbɛ) make the threshold conservative.
- 4-letter hits are 1 in 5 wrong.
- 19 lessons have no hits, mostly lessons with few OCR lines above 0.9 (R2-OCR-REPORT).
- The span is the CTC spike, not the word. Pitch work (E2b) needs a finer aligner (20 ms or less, `tone/EVAL.md`)
  run inside about ±0.5 s of each hit.

## Into the lexicon (derived view)

`registry.py teacher-new --spot spot` lists the 8,228 teacher forms that no written witness has, with the lessons
they appear in, how often Baba is heard saying them, and artefact flags. Nothing is committed to the chain.

| Tier | Forms | Rule |
|---|---|---|
| supported | 1,480 | heard at least once (1,269), or in 3+ lessons |
| artefact | 1,446 | N'Ko punctuation inside the word, or a doubled letter |
| single | 5,302 | one or two lessons, never heard |

647 supported forms are tone variants of written words, the same letters with Baba's marks.

## Data

GCS manifest entries:
- `baba-lesson-times-20261023`: times.json for 134 lessons.
- `baba-t1-emissions-20261023`: log-probs plus worker logs.
- `baba-slide-spot-t1-20261023`: per-lesson hits and decoys, and summary.json.

Lesson audio is not stored separately; `lesson_frames.sh --times` re-derives it from the Drive videos, and every
times.json records its audio sha256.

## Next

1. E2b on the 5+ letter hits: a 20 ms aligner around each hit, pitch per syllable, against Baba's own marks.
2. A spoken-hits test set (E3 candidate): hits at 7+ letters (about 98% precision), one per form per lesson.
3. Record `used` evidence for coinages if any coined candidate is heard (none searched yet).
