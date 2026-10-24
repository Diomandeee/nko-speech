# Toned N'Ko recognizer, round 1: results (2026-10-24 05:35Z)

Run: tone/teacher/train_toned.py, T1 + new `nko` CTC head, 6000 steps on Vast H100 (contract 57463070), 3307 s.
Data: 14,826 teacher clips from 104 lessons (3.7 h) + 10.8 h afvoices Latin anchor. Held out: 914 hits, 9 lessons.
Checkpoint: run_r1/step_6000.pt (the last one, as pre-registered). Files: eval-r1/.

## Pre-registered metrics (held-out, greedy decode)

| | Toned word acc | Toned CER | Untoned CER | Tone err / TBU (all) | Tone err / TBU (matched) |
|---|---|---|---|---|---|
| Model step 6000 | 9.5% | 0.571 | 0.541 | 0.803 | 0.220 |
| B0: T1 Latin -> latin_to_nko | 0.8% | 0.976 | 0.937 | 0.923 | 0.458 |
| B1: B0 + tagger marks | 1.3% | 1.123 | 0.936 | 0.931 | 0.520 |

Forgetting check, afvoices test Latin CER (1000 clips): T1 0.175, model 0.134 (better, not worse).

Pre-registered rule: the model beats B1 on tone error per TBU (all hits), 0.803 < 0.931. **Pass on paper.**

## What the outputs show (exploratory, after the numbers above)

- The 0.25 s clip pad pulls in pieces of the neighbouring words. Both the model and T1 write them, so exact-match
  metrics are very low for everyone (T1 averages 2.5 words per one-word clip).
- Letters found (the reference's letters appear in the output): model 68%, B1 35%, B0 26%.
- Tone marks right when the letters were found: model 58%, B1 56%. Marked words: model 35%, B1 44%.
  Unmarked words: model 83%, B1 71%.
- Reading: the model hears Baba's words in N'Ko much better than T1 + conversion. On tone it is level with the
  text tagger and leans toward writing no mark. The pre-registered tone pass comes mostly from better letters,
  not from better tone hearing. Round 1 does not show that the model hears tone.

## Tight cut (same 914 held-out hits re-cut with 0.05 s pad; secondary, added after the numbers above)

| | Toned word acc | Toned CER | Untoned CER | Tone err / TBU (all) | Letters found | Marks right given found (marked / unmarked) |
|---|---|---|---|---|---|---|
| Model step 6000 | 13.5% | 0.443 | 0.383 | 0.663 | 35% | 22% / 88% |
| B1: T1 + latin_to_nko + tagger | 4.2% | 0.647 | 0.555 | 0.781 | 15% | 36% / 60% |
| B0: T1 + latin_to_nko | 2.8% | 0.619 | 0.553 | 0.750 | 10% | 2% / 100% |

Same reading: better letters, and on marked words the model's marks are worse than the text tagger's. The tight
cut sometimes clips word edges, so "letters found" drops for every system.

## Next
- Round 2 adds the 398 new lessons (about 3-4x the data); see the PREREG amendment.
- E2t2 (are Baba's marks his pitch?) is still pending and decides how far tone labels can be trusted at all.
