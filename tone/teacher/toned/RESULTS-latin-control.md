# Does the toned N'Ko head improve Latin? Control run (2026-10-24 08:48Z)

Question from Mohamed: does training N'Ko (by proxy) improve the Latin benchmark?

Design: the control is round 2 with the `nko` head and loss removed (`--heads latin`). Everything else is identical:
T1 init, round-1 + round-2 teacher clips (their Latin spellings still train `latin`), the same 10.8 h afvoices
anchor, same planned batches, seed, 6000 steps, schedule, H100. So round 2 minus control is the effect of the N'Ko
head alone. Greedy decode, leaderboard normalization (train_w2vbert.norm).

| Model | afvoices test CER (1000) | Kunkado dev CER (600) | Kunkado dev WER |
|---|---|---|---|
| T1 (start point) | 17.46 | 19.22 | 42.34 |
| Round 1 (nko + latin, r1 clips) | 13.43 | 18.65 | 40.29 |
| Round 2 (nko + latin, r1+r2 clips) | 13.38 | 18.70 | 40.11 |
| **Control (latin only, r1+r2 clips)** | **12.82** | 18.77 | **39.69** |

T1 on Kunkado dev reproduces the earlier recorded greedy score (19.11 CER / 42.07 WER) within 0.3, so the set and
scoring match the project's previous numbers.

## Answer
No. On the identical recipe, the model without the N'Ko head is as good or slightly better at Latin
(afvoices 12.82 vs 13.38; Kunkado CER 18.77 vs 18.70, a tie; WER 39.69 vs 40.11). The whole drop from T1 comes
from more Latin training (6000 more steps on afvoices plus Baba's speech with Latin labels), not from N'Ko.

## Limits
- One seed per arm; differences of ~0.5 CER points are within what reseeding could move.
- MALIBA bambara-asr-benchmark references are not public, so it was not scored here. Prediction CSVs for all four
  models are in eval/bench_{T1,r1,r2,ctl}.csv, ready for the MALIBA-AI leaderboard if Mohamed wants them submitted.
- Kunkado dev (out-of-domain conversational speech) is the closest local stand-in for the benchmark.
