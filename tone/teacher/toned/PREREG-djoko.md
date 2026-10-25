# Djoko pilot: does the toned recognizer carry to other voices? Pre-registration (2026-10-25 03:50Z, before any number)

Why: every result so far is one speaker (Baba). Djoko (Koman Diabate's Bambara series, @komandiabate-filmdjoko4083,
1,078 videos, audio for 1,051 in the private HF dataset Diomande/nko-djoko-baba-audio-private) is multi-speaker,
conversational Bambara. It has no N'Ko subtitles and no burned-in subtitles (metadata: subtitles={}; six sampled frames
from two local videos show only the channel logo), so this is a label-free test.

## Data
- Djoko: 10 episodes chosen before decoding by sorting the HF audio files (opus + webm) by sha256 of the video id and
  taking every len/10-th (list: djoko_pilot_files.txt). Audio already on HF; no new YouTube downloads.
- Baba control: the three phase-7 held-out lessons (7eUCBnvtnS4, ImxgjPySh7k, lPTLJBmgjZA), decoded again in the same
  run with the same code, so the two sides differ only in the audio.

## Decoder
Round 5 E (nko-tone-r5-E-20261024), the phase-7 reference decoder (transcribe.py): 20 s windows, middle 18 s kept,
segments at pauses >= 240 ms, greedy letters + classifier marks. Segments of >= 1 s with >= 2 words are measured.

## Measures (per side, pooled over segments, weighted by words or vowels)
1. **Pitch agreement** (tone, label-free): per segment, F0 (Praat, 10 ms) in semitones re the segment median with
   declination removed (pitch_evidence.normalize_f0); over vowels the classifier marked high or low with >= 2 voiced
   frames, the share whose mean F0 is on the predicted side of 0 (high above, low below). Chance is 50%.
2. **Letter consistency** (letters, label-free): untoned CER between the `nko` head's letters and the `latin` head's
   reading converted with labels/latin_to_nko (spaces removed). Both heads hear the same audio; low disagreement means
   the two readings agree, not that either is right.
3. **Lexicon rate**: share of output words (marks removed) in written_lexicon.txt.
4. Reported: words per minute, share of low-confidence tones (< 0.6), share of segments with any output.

## Reading rules (fixed now)
- "Tone carries over": Djoko pitch agreement >= Baba's minus 5 points AND > 55%.
- "Letters carry over": Djoko letter consistency CER <= Baba's + 0.10 AND lexicon rate >= Baba's - 10 points.
- If tone does not carry over, the follow-up is multi-speaker training data, not more Baba.

## Not claimed
Pitch agreement is a proxy: sentence intonation, emotion and speaker overlap all move F0 in a sitcom, so Djoko's ceiling
is lower than Baba's for reasons unrelated to the model. Letter consistency between two heads of one model can agree on
the same mistake. A person reading Djoko transcripts remains the real check.
