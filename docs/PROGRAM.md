---
status: current
describes: [nip/, tone/, tone/ocr/, lexicon/, labels/, lm/, eval/]
owner_lane: nko-speech-ondevice-rebuild
---

# The N'Ko program (from 2026-10-22)

This is the authority for what the program does and in what order. The doctrine is `nip/` (NIP-0011..0015); the
history of how we got here is `docs/LINEAGE.md`; `docs/PLAN.md` is plan revision 2 (the speech and tone plan), kept as
history. Every line states its rung on the NIP-0011 ladder (specified, measured, replicated, human-checked).

## What the program rests on

Two things nobody had before this program:

1. **A teacher with toned text on screen.** Baba's 135 lessons (109 h video on Drive; 323 h of his audio on the
   private HF repo). His slides carry fully toned N'Ko, and he talks about what is on screen. All 134 lessons
   with video have been reduced to 31,603 de-duplicated frames (Mac4 `baba/frames-all`).
2. **A reader for those slides.** Our own N'Ko OCR, with marks: OCR gate passed (80.2% lexicon hit,
   91.4% marked-tone agreement with an independent reader, `tone/ocr/R1-OCR-REPORT.md`).

Together with written N'Ko (Wikipedia, nicolingua including Baba's own writing) and the tone tagger, that is the
foundation: toned N'Ko from a teacher, tied to the moment he speaks it.

## Lines

### 1. Teacher line (the foundation) — NIP-0013
- Done (measured): OCR v1; frames for all lessons; OCR v2 (more fonts, geometric jitter; mark error on noisy
  koussedia 21.26% to 1.72%, lesson 1 lexicon hit 80.2% to 88.1%) read every frame; lines at conf >= 0.9 (93.3%
  lexicon hit) are teacher witnesses in the lexicon (line 4). `tone/ocr/R2-OCR-REPORT.md`.
- Done (measured, decoy-calibrated): **slide-time alignment.** Every frame has its time; T1 log-probs over all 109 h;
  slide words searched in their slide's window against length-matched decoys. 14.7% of slide words are heard (decoys
  2%): 43,380 unique hits, 18,329 of 5+ letters at about 95% precision. `tone/teacher/R1-TEACHER-ALIGN-REPORT.md`.
- Next: E2b on the 5+ letter hits (20 ms aligner around each hit, pitch per syllable against Baba's marks); a
  spoken-hits E3 candidate set from the 7+ letter hits (about 98% precision).
- Cost: CPU on Mac4. Blocker: none.

### 2. Tone line — NIP-0012
- E1 text tone (measured): tagger 9.73% wiki / 7.23% Baba tone-unit error.
- E2 is written tone audible in our recordings (measured, FAIL): AUC 0.58 tune / 0.53 dev, gate 0.65. Signal is real
  (shuffle 0.50), weak. Exploratory: unmarked vowels pitch like high.
- Next: E2b, pre-registered in `tone/EVAL.md`: unmarked joins high, a 20 ms aligner, Maninka read speech (Baba).
  Teacher-line windows give a second E2b set in his own dialect.
- E3 (speech tone test set): needs E2 (or E2b) and the OCR gate. Not built.

### 3. Speech line — NIP-0011, NIP-0012
- R0 phone bench (FastConformer, omniASR-CTC, tagger as Core ML on the 16 Pro Max). Blocked on the Mac4 Xcode
  license tap and phone pairing (GO-3).
- R2 bake-off on Vast: backbones x {Latin head, canonical N'Ko head}, plus the toned-head control; includes the
  NIP-0015 arms. Blocked on GO-4 (spend).
- R3 teacher-student: pseudo-label Djoko (260 h) and Baba (323 h); agreement thresholds reported per source.
- R4 app `ios/NKoListen`: CTC -> segment tier -> tagger -> (pitch rescoring only if E2b passes) -> toned N'Ko.

### 4. Lexicon line — NIP-0014
- `lexicon/registry.py`: one append-only, hash-chained lexicon with witness and coin records.
- Built (measured), 4 versions, `verify` ok: v1 nqowiki words, v2 nicolingua by file, v3 Baba OCR at conf >= 0.9
  (17,264 toned forms; 95.15% of his tokens are in written N'Ko; 8,228 forms are not, 419 of them in 3+ lessons).
- v4: the 2026-04 neologism candidates, re-derived from Latin (the old N'Ko had the vowel swap), toned by the tagger:
  1,522 candidates, 362 rejected as existing words, 88 with an unattested root; 183 flagged tone neighbours.
  They stay candidates until used or checked.
- Done: `registry.py teacher-new` (derived view) splits the 8,228 teacher-only forms into 1,480 supported (heard or in
  3+ lessons), 1,446 artefacts, 5,302 single.
- Next: `used` records (a coinage seen in a witness dated after it was coined). No path depends on a human check.

### 5. Representation line — NIP-0015
- Known (measured, single seed, untoned labels): N'Ko about 2.6 points better than Latin on unseen words (Exp F and
  H); seen words tie or Latin wins.
- Next: the NIP-0015 protocol inside R2: (a) segmentation with two seeds and bootstrap intervals; (b) tone recovery,
  text half now (E1), speech half when human toned speech references exist.

## Retired (measured null or superseded; not to be cited as results)
- TAR (depth attention over trajectory): 29.95 vs 29.98 CER.
- FAC as an ASR objective: no recognition gain in V8. Its synthetic pitch-coding result stays a codec note.
- The string-level LLM corrector: collapses to copying; ungoverned it hurt (+15.94 pp CER).
- Trajectory scalars as a script effect; z_t claims.
- Motion sigils as linguistic units: they stay in the motion lane (inscription series, NIP-0001..0010).
- "N'Ko CER <= Latin CER by construction": refuted by the pilot; NIP-0015 replaces it.

## Mohamed's taps (one batch)
1. Face ID on Fabric request 6cd960ece5e1ea3e (Mac4 Xcode license; R0 and Mac4 git).
2. Pair the phone with Mac4 (GO-3).
3. Request access to `sudoping01/nko-asr` and `nko-tts` on Hugging Face (possible toned speech references).
4. Go or no-go on the 42 YouTube videos never downloaded (15 Baba, 27 Djoko).
5. Optional: a paid Gemini or working OpenAI key, for a third OCR reader.
