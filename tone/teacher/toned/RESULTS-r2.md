# Toned N'Ko recognizer, round 2: results (2026-10-24 08:00Z)

Run: train_toned.py from T1, round-1 + round-2 teacher hits (31,688 clips, 8.4 h; round 2 = 16,862 hits from 179 of
the 398 new lessons, threshold -0.3545 from their spot summary) + the same 10.8 h afvoices anchor, 6000 steps,
H100, last checkpoint run_r2/step_6000.pt. Held out: 914 round-1 hits (9 lessons) + 1,527 round-2 hits (19 lessons).
Rules: PREREG.md including the round-2 amendment written before any round-2 number. Files: eval-r2/.

## Primary (pre-registered metrics, standard 0.25 s cut)

| Held-out set | System | Toned word acc | Toned CER | Untoned CER | Tone err/TBU (all) | Tone err/TBU (matched) |
|---|---|---|---|---|---|---|
| r1 (914) | Round 2 model | 10.8% | 0.545 | 0.511 | 0.771 | 0.244 |
| r1 (914) | Round 1 model | 9.5% | 0.571 | 0.541 | 0.803 | 0.220 |
| r1 (914) | B1 T1 + tagger | 1.3% | 1.123 | 0.936 | 0.931 | 0.520 |
| r2 (1,527) | Round 2 model | 8.9% | 0.539 | 0.499 | 0.774 | 0.248 |
| r2 (1,527) | B1 T1 + tagger | 2.3% | 1.074 | 0.874 | 0.903 | 0.468 |
| r1+r2 (2,441) | Round 2 model | 9.6% | 0.541 | 0.504 | 0.773 | 0.247 |
| r1+r2 (2,441) | B1 T1 + tagger | 1.9% | 1.091 | 0.896 | 0.913 | 0.484 |

Metric-4 rule (beat B1 on tone error per TBU, all hits): passes again (0.773 < 0.913).

## Tone claim from the amendment: marks right given letters found, **marked** words

| Set | Round 2 model | B1 tagger | Verdict |
|---|---|---|---|
| r1+r2, standard cut | 24.3% | 43.0% | **fail** |
| r1+r2, tight cut | 15.2% | 44.1% | **fail** |
| r1 only, standard | 27.2% (round 1 model: 35.0%) | 43.5% | fail |

Unmarked words: model 89.4% vs tagger 77.1% (standard). Letters found: model 64.6% vs B1 34.6%.

## Reading
- Round 2 does **not** show that the recognizer hears tone. With twice the data it writes marks even less often on
  words that carry them; it has learned the majority answer (about 63% of TBUs are unmarked).
- It is a much better N'Ko word recognizer than T1 + conversion: letters found ~2x, toned CER 0.43 vs 0.63 on the
  tight cut, exact words ~2.4x.
- E2t2 passed: Baba's marks do follow his pitch (AUC 0.66). So the labels carry a real but moderate acoustic signal,
  and plain CTC over toned characters does not pick it up. That points at the model setup, not the labels.

## Next options (not run)
1. The brief's second arm: segment head + per-TBU tone classifier pooled over the seg alignment, with an explicit
   F0 contour input and class-balanced loss, so marks are a decision per vowel instead of rare CTC symbols.
2. Fusion: the recognizer's segment output + tagger prior + per-vowel pitch evidence (the E2t2 features).
3. Report tone separately from letters; ship the untoned/segment output now, toned later.
