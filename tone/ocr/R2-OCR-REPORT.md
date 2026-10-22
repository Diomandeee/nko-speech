---
status: current
describes: [tone/ocr/ocr.py, tone/ocr/FONTS.md, tone/ocr/lesson_frames.sh, lexicon/registry.py]
owner_lane: nko-speech-ondevice-rebuild
---

# R2-OCR: the second reader model and every Baba lesson read (2026-10-22)

R1 (`R1-OCR-REPORT.md`) passed the OCR gate with one model. This round trained a second model on more fonts and
geometric jitter, kept it because it reads marks far better on an unseen font, read every lesson frame with it, and
put the confident lines into the lexicon as teacher witnesses (NIP-0013, NIP-0014). Rung: measured, one model, one run.

## What was trained

Same network as R1 (CRNN + BiLSTM + CTC, 4.3M parameters), trained from scratch. Synthetic lines only: 158,863
train lines + 1,000 held out, rendered from the tagger's train split in the seven fonts of `FONTS.md` (R1 had three),
with faux bold, horizontal stretch, shear and slight rotation (`warp` in `ocr.py`) so a mark's position relative to its
letter varies. 16,000 steps on Mac4 CPU, 2 h 11 min. Checkpoint: manifest `nko-ocr-crnn-v2-20261022` (sha256
7682a0e2..., 17,373,101 B). Afronik is kept out of training, so koussedia stays an unseen-font test.

## v1 against v2

Error rates in percent. Mark = error on the mark sequence, base = CER on the letters with marks removed.

| Test | v1 CER / mark / base | v2 CER / mark / base |
|---|---|---|
| held-out synthetic (own fonts) | 1.73 / 0.48 / 2.10 | 0.59 / 0.30 / 0.67 |
| koussedia v0 (clean, unseen font) | 6.91 / 17.06 / 3.94 | 6.38 / 9.03 / 5.59 |
| koussedia v1 (noisy, unseen font) | 10.04 / 21.26 / 6.79 | 4.76 / 1.72 / 5.65 |
| Baba lesson 1 (68 frames): lexicon hit | 80.22% of 814 words | 88.11% of 841 words |

**v2 is the model used.** It halves mark error on clean koussedia and cuts it by twelve times on noisy koussedia,
which is what matters for a toned lexicon. **Regression:** base-letter CER on clean koussedia got worse (3.94 to
5.59). The likely cause is the DejaVu and unifont glyph shapes pulling letters away from Afronik's; not tested. Eval
files: manifest `nko-ocr-v2-eval-20261022`.

## Every lesson

`lesson_frames.sh` reduced all 133 downloaded lessons to de-duplicated frames (`baba/frames-all`, 31,603 frames,
7.4 GB, no failures). `ocr.py frames --region auto` read them in four shards on Mac4 (2 threads each, about 3
frames/s together). 31,592 frames produced at least one line; 275,696 lines in all. Output: manifest
`baba-lessons-ocr-v2-20261022` (`lessons_ocr_v2.jsonl` sha256 e4e34bec...).

Confidence against lexicon hit (share of a line's words found in the written lexicon), all lessons:

| Line confidence | Lines | Words | Lexicon hit |
|---|---|---|---|
| < 0.50 | 1,480 | 314 | 68.2% |
| 0.50 - 0.70 | 34,671 | 40,320 | 56.7% |
| 0.70 - 0.80 | 55,592 | 155,908 | 80.0% |
| 0.80 - 0.90 | 79,134 | 493,193 | 85.9% |
| 0.90 - 0.95 | 77,103 | 918,048 | 92.8% |
| 0.95 - 1.00 | 27,716 | 312,480 | 94.9% |

The 0.9 floor from R1 holds on the full run: lines at or above it hit 93.3% of the time, against 82.9% below.
Lexicon hit is a floor on accuracy only where the written lexicon has the word; a correct Baba word that Wikipedia and
nicolingua never wrote counts as a miss.

Per lesson, among the 115 lessons with at least 200 words above the floor: median hit 91.8%, range 54.2% to 99.1%.
The lowest five (DozQH5_VEOo 54.2%, kijKb7h8Lpc 66.8%, XhaR7cTgYl8 66.9%, D4Lkpq2BzRE 69.6%, tf23XW3AiPo 70.9%) are
the ones to look at first for layouts `--region auto` crops badly. The median lesson keeps 39.6% of its lines; five
lessons keep under 8% (qb5kGLcynA8, m6DssYGKF6c, kijKb7h8Lpc, AzIsNhticMA, riN_sXAJM6Q).

## Into the lexicon

`registry.py add-ocr --min-conf 0.9` kept 104,819 lines and wrote lexicon v3 (50,629 witness records, sha256
4617ed0c..., source `baba-ocr:<lesson>`, each with frame, line box and checkpoint sha12). Result:

- 17,264 distinct toned forms from Baba's slides (1,228,414 tokens), from 128 lessons.
- 95.15% of his tokens are forms already in written N'Ko. 8,228 forms (4.85% of tokens) are not.
- Of those 8,228: 2,176 have letters that written N'Ko has, with different tones; 1,186 recur in two or more
  lessons, 419 in three or more.
- The recurring ones include real words (ߜߋ߬ in 25 lessons, ߖߍߘߍ in 22, ߛߌߙߊߟߊ߲ in 16) and OCR artefacts
  (punctuation ߸ stuck to a word, doubled letters such as ߘߘߊ, ߌߌ). The witness tier does not separate them;
  recurrence across lessons is the cheapest filter and is not applied yet.

Lexicon v4 then took the 2026-04 neologism candidates (`registry.py coin`, NIP-0014): of 1,972 that parse, 362 are
rejected because the toned form is already an attested word, 88 because a root is not attested; 1,522 stay
candidates. 183 candidates have an attested word with the same letters and different tones (flagged, allowed).
521 carry a tagger-proposed gbarali elision and 1,081 carry at least one mark. The tagger's confidence on coined words
is low (mean of each word's least confident label 0.655; 627 words below 0.6), which is expected for words nobody
has written. Chain: 4 versions, `verify` ok. Manifest `nko-lexicon-registry-v4-20261022`.

## Not done

- A second reader over the full run (R1 used one on lesson 1 only). No working Gemini or OpenAI key.
- The cross-lesson recurrence filter for teacher-only forms.
- Slide-time alignment (PROGRAM.md line 1, next).
