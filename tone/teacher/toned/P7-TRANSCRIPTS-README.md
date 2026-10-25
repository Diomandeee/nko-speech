# Phase 7: three full lessons transcribed by the reference model (2026-10-25 02:48Z)

Model: round 5 arm E (`nko-tone-r5-E-20261024`), greedy letters + classifier marks (the reference decoder).
Lessons: three held-out lessons, never used in any training or tuning:

| Lesson | Length | Segments | Words | In lexicon | Low-confidence tone |
|---|---|---|---|---|---|
| 7eUCBnvtnS4 | 36.8 min | 760 | 6,560 | 90.1% | 16.3% |
| ImxgjPySh7k | 46.5 min | 935 | 8,229 | 91.4% | 14.7% |
| lPTLJBmgjZA | 51.6 min | 1,266 | 6,967 | 90.8% | 16.0% |

## How to read the .txt files
- `[mm:ss]` start time of the segment (segments are split at pauses of 240 ms or more).
- First line: toned N'Ko as the model writes it. Second line: the same model's Latin reading of the same audio.
- `?` after a word: the word (marks ignored) is not in the 189K-form written lexicon. Often a real word missing from the
  lexicon, a name, or a French loan; sometimes a recognition error.
- `ˀ` after a word: at least one of its tone marks has confidence below 0.6.
- `.jsonl` files hold the same per segment, with per-word lexicon and tone-confidence fields, for analysis.

## What to expect
- Read-aloud slide lines come out close to the slide text (example: lPTLJBmgjZA at 13:47, one long-vowel mark and one
  word split away from the slide over 16 words).
- Explanatory speech is harder: the 85% tone figure is from read sentences; on free speech the model's marks agree with
  measured pitch only about 57% of the time (phase 6b), so expect more tone errors there than in read lines.
- French words and code-switching are written in N'Ko letters as heard and usually carry `?`.
- Single speaker: this is Baba's voice, the only voice the model has learned tone from.
