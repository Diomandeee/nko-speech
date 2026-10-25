# Round 7: multi-speaker self-training on Djoko. Results (2026-10-25 15:50Z)

Rules: PREREG-r7.md (10:20Z, before any number). Box: A100 PCIE 40 GB (Vast, $0.34/h). Files: eval-r7/.

## Pseudo-labels (244 Djoko episodes, 59.9 h decoded; lexicon + confidence filters, no pitch filter)

| | Count | Share of candidates |
|---|---|---|
| Candidate segments (2-12 s, >= 3 words) | 15,649 | |
| Pass lexicon | 11,205 | 71.6% |
| Pass confidence | 5,971 | 38.2% |
| (Would pass pitch, recorded only) | 2,762 | 17.7% |
| **Kept** | **4,601 segments, 4.52 h** | 29.4% |

Djoko passes both filters far less often than Baba did (6b: lexicon 86%, confidence 73%): new voices, overlap, slang.

## Results

| | Djoko pitch agreement (12 held-out eps) | Baba words tone | Baba sentences tone | Baba sentence CER* | Latin CER |
|---|---|---|---|---|---|
| Round 5 E (reference) | **56.1%** (5,104 vowels) | **70.0%** | **85.2%** | **0.097** | 0.1356 |
| **H: + Djoko pseudo-phrases** | 55.2% (3,493) | 68.9% | 83.8% | 0.105 | 0.1329 |
| G: + pseudo, marks shuffled | 49.4% (957) | 62.8% | 60.2% | 0.105 | 0.1339 |

*untoned CER, spaces removed.

Djoko, reported but not independent (the filters select for these):

| | Lexicon rate | nko/latin letter consistency CER | Low-confidence tones |
|---|---|---|---|
| E | 85.8% | 0.147 | 27.3% |
| H | 87.3% | 0.136 | 5.9% |
| G | 87.8% | 0.133 | 64.2% |

## Verdicts (PREREG-r7)
- Djoko tone, H >= E + 2.0 pitch agreement: **FAIL** (-0.9). H >= G + 1.0: pass (+5.8).
- Baba words H >= E - 1.0: **FAIL** (-1.1). Baba sentences H >= E - 1.0: **FAIL** (-1.4).
- Baba sentence letters within +0.01: pass (+0.008). Latin: pass.
- **Round 7 fails as pre-registered.**

## Reading
1. Training on its own Djoko transcripts made the model much more sure of itself (low-confidence tones 27% -> 6%) and
   slightly more self-consistent on Djoko letters, but no better at tone: pitch agreement did not rise, and H marks
   fewer vowels high or low (3,493 vs 5,104), drifting back toward "no mark".
2. It cost a little on Baba (tone -1.1 and -1.4 points), so the self-labels pulled the model off its real labels.
3. The shuffled control again collapses (G 49.4% on Djoko, 60.2% on Baba sentences), so the marks in the pseudo-labels
   do steer the model; they just steer it toward E's own habits, not toward better tone.
4. With 6b, this closes the self-training line: on Baba (+1.3, under the bar) and on Djoko (no gain, small regression),
   the model cannot teach itself tone. New tone supervision has to come from outside the model.

## Recommendation
Keep round 5 E as the reference. H and G are kept for the record. Next tone gains need real labels: more read-aloud
sources like Baba's slides from other teachers, or a small toned Djoko set from a fluent reader (Mohamed's call).

## Cost
Box about 4.7 h at $0.34/h, about $1.60.
