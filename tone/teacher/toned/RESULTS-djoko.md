# Djoko pilot: results (2026-10-25 04:05Z)

Rules: PREREG-djoko.md (03:50Z, before any number). Model: round 5 E, phase-7 decoder. Box: A100 PCIE 40 GB (Japan,
$0.34/h, 57605720). Files: djoko-pilot/ (13 transcripts .txt/.jsonl, djoko_report.json).
First run lost the first two episodes to a mangled id list (Mac4's `ls` wrapper adds sizes) and crashed on numpy ints in
JSON; both fixed and the whole set re-run before reading any number.

## Measures (segments >= 1 s with >= 2 words)

| | Baba control (3 held-out lessons) | Djoko (10 episodes) |
|---|---|---|
| Speech measured | 89.6 min, 19,352 words | 55.4 min, 13,189 words |
| Words per minute | 216 | 238 |
| **Pitch agreement** of high/low marks (chance 50%) | 56.6% (11,828 vowels) | **57.0%** (4,245 vowels) |
| **Letter consistency** CER, nko vs latin head | 0.089 | **0.128** |
| **Lexicon rate** | 91.1% | **85.9%** |
| Words with a low-confidence tone | 16.0% | 25.9% |

## Verdicts (PREREG-djoko)
- Tone carries over (Djoko >= Baba - 5 and > 55%): **PASS** (57.0 vs 56.6).
- Letters carry over (CER <= Baba + 0.10, lexicon >= Baba - 10): **PASS** (0.128 vs 0.089; 85.9% vs 91.1%).

## Reading
1. **Letters transfer to other voices with a modest drop.** The two heads agree a bit less (+0.04 CER) and 5 points
   fewer words are in the lexicon; partly harder audio (overlap, music, faster speech: 238 vs 216 words/min) and
   partly names, French and slang a lexicon built from written N'Ko doesn't hold.
2. **The tone result is a tie at a low level, not a win.** On free speech, Baba's own marks agree with his pitch only
   56.6%, barely above chance (phase 6b saw 57% too). Djoko matches that. Pitch-sign agreement is dominated by sentence
   intonation in free speech, so this proxy can't separate "hears tone" from "doesn't" at this level. It does show no
   collapse on new voices; it does not show the 85% read-sentence figure holds on Djoko.
3. The model is less sure on Djoko (26% low-confidence tones vs 16%), which matches the audio being new to it.
4. Reading a transcript (wqJaX6-xgq4) shows the expected shape: many short turns, single words, some run-together
   strings at overlaps, and readable Bambara in the Latin line underneath.

## What would settle tone on Djoko
A small labelled check is the only clean answer: a few hundred Djoko lines written in toned N'Ko by a fluent reader. That
is human annotation, which this project has avoided by rule, so it is Mohamed's call. Without it, the next label-free
step is training on Djoko audio (multi-speaker) with filtered pseudo-labels, which phase 6b showed adds little on Baba.
