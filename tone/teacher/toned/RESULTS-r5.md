# Round 5: toned phrases from whole slide lines + tone context. Results (2026-10-24 16:30Z)

Rules: PREREG-r5.md (step 1 at 14:50Z, step 2 at 15:00Z, both before their numbers). Step 1: RESULTS-r5-step1.md
(GO: 2,173 lines, 2.86 h, 4.9% est. false). Step 2 data: round-4 words (31,365) + 2,032 training phrases; held out:
2,424 words (27 lessons) and 143 phrases (18 lessons). Phrase vowel spans from a CTC forced alignment through round
3 arm A (2,171/2,175 aligned). Arms D (words + phrases) and E (D + a BiGRU over each unit's vowel sequence), round-3
recipe, one H100 each, 45 min each. Files: eval-r5/. Decode note: this round's scorer keeps the nasal mark inside its
vowel's span and decomposes words separately (no gbarali across word boundaries); every system in the table was
re-scored with it.

## Marked-word aligned-vowel tone accuracy (the model's own letters)

| | Words (2,424) | Phrases (143 sentences, 2,047-2,240 marked vowels) |
|---|---|---|
| Round 3 arm A (reference) | 68.9% | 68.2% |
| Round 4 | 68.4% | 70.2% |
| Arm D: + phrases | 66.9% | 85.3% |
| **Arm E: + phrases + context** | **69.8%** | **85.2%** |
| Tagger on E's letters | 67.3% | 77.0% |
| E's own CTC marks | 63.2% | 82.3% |

Per-class recall on phrases, E vs round 3 A: high 0.76 vs 0.38, low 0.84 vs 0.58, none 0.91 vs 0.92, elided 0.94 vs 0.93.

## Letters and Latin

| | Words untoned CER (pre-reg, space-sensitive / spaces removed) | Phrases untoned CER (same) | afvoices Latin CER |
|---|---|---|---|
| Round 3 arm A | 0.321 / 0.310 | 0.296 / 0.194 | 0.1362 |
| Arm D | 0.420 / 0.334 | 0.120 / 0.098 | 0.1329 |
| Arm E | 0.425 / 0.338 | 0.118 / 0.098 | 0.1358 |

The pre-registered CER counts spaces. Round 3 A never writes a space (it glues the neighbour fragment onto the word);
D and E write the fragment as a separate word, which is right but costs one character per clip. The spaces-removed
column is the fairer letter comparison and is the one read below; the pre-registered column is kept for the record.

## Verdicts (PREREG-r5 step 2, judged on E)
- Words, no regression (>= round 3 A - 1.0 on marked tone): 69.8 vs 68.9: **PASS** (+0.9).
- Phrase claim (> round 3 A by >= 2.0 and > tagger): 85.2 vs 68.2 (+17.0) and vs 77.0: **PASS**.
- Letters: E within +0.02 of D: **PASS** (0.338 vs 0.334). Latin within +0.5 pt: **PASS**.
- Reported, not a rule: E's letters on isolated words are worse than round 3 A's by 0.028 (spaces removed) while on
  sentences they are twice as good (0.098 vs 0.194). D without the context layer failed the word rule (66.9).

## Reading
1. Whole-sentence training is what the model was missing. 2.6 h of read sentences moved sentence tone by 17 points
   and halved sentence letter errors; 29% more isolated words (round 4) had moved nothing.
2. The context layer is what keeps isolated words from paying for it (D 66.9 -> E 69.8) and costs nothing on phrases.
3. The isolated-word clips are now the odd domain: real use is continuous speech, which is where E is strongest.
4. Phrases are also what makes the tagger useful: on E's sentence letters the spelling-only tagger reaches 77%,
   up from 54% on round 3 A's letters, because the letters are right more often.

## Recommendation
**Arm E (nko-tone-r5-E-20261024) replaces round 3 arm A as the reference model.** Next: lexicon letters +
classifier marks in one decoder on E's logits (eval-r5/logits_E.npz is saved), then step 3 (self-training on the
unlabelled 400 h) with its own pre-registration and control.
