---
status: plan
project: nko-speech
date: 2026-10-22
revision: 2 (tone moved into the core; R1 lexicon, converter and artifacts already merged)
verified_commit: 26116ce
owner_lane: nko-speech-ondevice-rebuild
---
# Speech in, N'Ko out, with tone, on the iPhone (inside Foundry)

## Context
Goal: Mohamed speaks Manding and the phone writes real N'Ko, tone included. The Latin benchmark track is closed.
Mohamed's rules for this revision: tone is part of the core, not a research annex ("if nothing we trained had tone,
it's fake"; no benchmark exists, so we define it); annotation is not available in any form; Baba's lessons are the
strongest leverage; all our data gets used.

Done since revision 1 (all merged through the gate, GitHub main = 26116ce): `labels/nko_lexicon.py` (attested
lexicon from N'Ko Wikipedia), `labels/latin_to_nko.py` (Latin -> canonical untoned N'Ko, 94.05% agreement with
attested spellings), `labels/R1-FINDINGS.md`, manifest entries for the Wikipedia dump, word counts and lexicon in
GCS (decision 43). Hugging Face access is restored on Mac1 and Mac4 (2026-10-22); the private audio repo holds
Baba 518 files / 323 h and Djoko 1,051 files / 260 h, reconciled against the Mac4 acks (103 Baba files are m4a/mp4/webm,
not opus; `GdF5Uq2WJM4` is a 4.7 KB empty track).

Facts from today's reconnaissance that shape the plan:
- **A text tone tagger already exists** on Mac4 `~/Developer/nko-tone/` (Program v2 task 5, 2026-10-20): character
  BiLSTM that restores U+07EB..U+07F3 on stripped N'Ko; test vowel-mark error 15.9%, word accuracy 79.1%, trained on
  Wikipedia + OLDI seed + nicolingua, document-split 90/5/5 with dedup. Scripts `prep_and_baselines.py`,
  `train_tagger.py` (11 KB text), data `data/{train,dev,test}.txt` (11 MB), `tagger_bilstm.pt` (10 MB).
- **Toned N'Ko text we can download:** N'Ko Wikipedia (have; 79.7% of tokens marked) and nicolingua-0005
  (github.com/mdoumbouya/nicolingua-0005-nqo-nmt-resources, CC BY-SA 4.0, 3.29M words; includes
  `baba_mamadi_diane_monolingual_001/002`, 12 MB of Baba's own writing, 60.6% of vowels marked, 13.1% of words
  unmarked). Toned Latin gold: UD_Bambara-CRB lemma column only (13.8k tokens, CC BY-SA). The CBR/CMR tonalized
  corpora are search-only and the site was unreachable: UNVERIFIED, not planned on.
- **Toned audio-paired data: none we can read.** `sudoping01/nko-asr` (16 GB, 10K-100K rows) and `nko-tts` on
  Hugging Face are gated behind a request; contents unverified. Baba's lessons: slides carry toned text but he
  explains, he does not read, so slides are a toned lexicon of what he discusses, not a transcript.
- **No N'Ko OCR exists locally**: tesseract has eng/osd/snum only, Apple Vision has no nqo, no easyocr/paddle. June used
  VLMs and two VLMs agreed on 30-50% of tone classes. `koussedia/nko-ocr-dataset` (HF, GPL-3.0, 358 MB) has 2,211
  N'Ko line images with transcriptions; Noto Sans NKo is installed on Mac1.
- **Eval sets:** Mac4 `~/Developer/nko-encoder-pilot/lm/tune_index.jsonl` (1,114 rows: id, src, row, dur, latin, nko
  letter-transliteration) and `lm/dev_refs.jsonl` (600 rows: id, latin, dur; kunkado test, `dev_rows()` in
  `train_w2vbert.py`). T1 Latin log-probs for both: `lm/final/run_T1/{tune,dev}_logits.npz`. Audio is fetched from HF
  by src/row (afvoices human-corrected parquet; kunkado human-reviewed test). LM text: `lm/corrected_pairs_290k_nko_standard.jsonl`
  (fields latin, nko_standard), kunkado/jeli via `EXTRA` in `train_w2vbert.py`, `lm/final/semi_{0,1}.jsonl`; KN3 in
  `language-plane/lm_decode.py`; 5-gram leakage guard in `build_lm_plus.py` guards bench_D only, not tune/dev.
- **N'Ko marks (Unicode, verified):** ߫ 07EB short high, ߬ 07EC short low, ߭ 07ED short rising, ߮ 07EE long
  descending, ߯ 07EF long high, ߰ 07F0 long low, ߱ 07F1 long rising, ߲ 07F2 nasalization, ߳ 07F3 double dot;
  ߴ/ߵ 07F4/5 tone apostrophes. What an unmarked vowel means is not settled by any source we could read, so "no mark"
  is its own class in every eval, never silently "default tone".

Ground rules carried over: one versioned feature front end; fixed N'Ko vocabulary; af vowel fix before any N'Ko
use; fp16/int8 must hold; Neural Engine placement only from an on-phone trace; human references only; release last;
nothing depends on annotation; Foundry flow for every text change, GCS + manifest for every binary.

## Tone in the core: the design
Target decomposes into two tiers, both shipped:
1. **Segment tier (CTC):** canonical untoned N'Ko = letters + ߲ nasal + ߯ as the one neutral length mark + ߜ߭ for g +
   separate plural, full vowels (no gbarali elision). This is what `latin_to_nko.py` produces and what every
   backbone in the bake-off trains on.
2. **Tone tier:** per vowel, one class in {none, ߫, ߬, ߭, ߮, ߯, ߰, ߱} (length given from tier 1, so a tier-1 ߯ vowel
   chooses among the four long marks or none; a short vowel among the three short marks or none). Produced by the
   text tagger (prior) rescored by acoustic pitch evidence over CTC-aligned syllables. Output = toned N'Ko.
   Elision (gbarali, ߴ/ߵ) is a deterministic post-rule on the toned string, applied only where Wikipedia attests it.

Why factorized: the program's own review (NKO-PROGRAM-V2, lesson 45-46) and the Yoruba/Bribri results: one CTC tier
emitting toned characters from scratch gets worse; restoring marks from text is a solved annotation-free recipe. The
bake-off keeps one toned-head arm as a measured control so the claim is tested on our data, not assumed.

## Phases (revised)

### R1 (CPU, Mac4), remaining work, in this order

**Status 2026-10-22 (R1 measured):** E1 tagger TBU error 9.73% wiki / 7.23% Baba (word-lexicon baseline 15.86 /
18.56). E2 FAILED its gate (AUC 0.58 tune, 0.53 dev vs 0.65): the tone tier ships text-only and E3 is not built;
E2b is pre-registered in tone/EVAL.md. OCR gate passed (lexicon hit 80.22%, marked-tone agreement with an
independent reader 91.35%). Reports: tone/R1-TONE-REPORT.md, tone/ocr/R1-OCR-REPORT.md, lm/R1-LM-REPORT.md.
**R1-a. Plan + onboarding fix (text, one gate task).** This plan goes into the repo as `docs/PLAN.md` (front matter
`status: plan`). `docs/ONBOARDING.md`: step 5 columns are `verdict, merged_sha` (not `decision`); step 7 fetch
must force-update the ref (`+main:refs/remotes/fork/main`) and check `git rev-parse fork/main` equals the fork tip
named in the merge commit message before pushing the history branch (today's second run pushed the previous fork's
tip; corrected by hand).

**R1-b. Tone data inventory + tone eval definition (`tone/INVENTORY.md`, `tone/EVAL.md`).**
- Download nicolingua-0005 `data/` N'Ko files (~31 MB) to Mac4, sha256, GCS `datasets/nicolingua-0005-nqo/<sha12>/`,
  manifest. Measure per file: tokens, share of vowels marked, share of words unmarked, mark histogram, and overlap
  with nqowiki (line-level dedup) so nothing in a test split appears in train.
- Import the Mac4 tagger scripts into `tone/` (PROVENANCE lines with sha256), data + checkpoint to GCS + manifest.
- Eval definition (written down before any number is produced):
  - **E1 text tone:** input canonical untoned N'Ko (nasal + length given, as tier 1 emits), classes as above; metrics:
    tone-class error over all vowels, over marked vowels, exact-word accuracy, and the same on words with 2+ toned
    variants in train. Test splits: Wikipedia document split (existing), and a nicolingua Baba-writing split (his
    register). Dedup both against train. Baselines reported: none / majority / word lexicon / existing BiLSTM retrained
    on the new input definition.
  - **E2 acoustic tone evidence (the first-principles gate, no annotation, no OCR):** on afvoices tune and kunkado
    dev audio: tagger predicts tone per vowel on the canonical N'Ko reference with a confidence; T1 forced alignment
    (torchaudio `forced_align` on the exported log-probs vs the Latin reference) gives syllable spans; F0 per span
    (librosa pyin, utterance-normalized, voiced frames only). Metric: AUC of mean normalized F0 separating
    tagger-confident high vs low syllables, per set, with a shuffled-label control. Pass: AUC >= 0.65 on both sets
    with control ~0.5. Fail means tone is not demonstrable from our audio + text, and the tone tier stays text-only
    until it is; the number is published either way.
  - **E3 speech tone test set (built only if E2 passes and R1-c OCR works):** Baba speech tokens where slide OCR,
    tagger and pitch agree (3-way vote, like the semi agreement filter); metrics: toned N'Ko CER and tone-class error
    on admitted tokens. README states the bias (agreement selects easy tokens) and that no human checked it.
- Run E1 (retrain the BiLSTM on the new input definition, ~15 min CPU/MPS on Mac4) and E2 now; report in
  `tone/R1-TONE-REPORT.md`. Audio for E2 comes from HF (token works), cached on Mac4; F0 and alignment code in
  `tone/pitch_evidence.py`; Latin syllabifier + converter give a 1:1 syllable map (canonical conversion is syllabic).

**R1-c. Baba lesson: frames + N'Ko OCR measurement (`tone/ocr/`).**
- `rclone copy gdrive:NKo-Baba/raw/1zNue0VHJJk/` (reading-and-writing lesson 1, 2022, 19 min, 1280x680, 32 MB) to
  Mac4 (not Mac1), sha256 vs receipt. ffmpeg scene-change frames (one per unique slide), inspect frames to record font,
  layout, mark legibility at 680 px (this is a look, not a label).
- OCR: train a line recognizer ourselves (CRNN + CTC over the N'Ko block incl. marks, right-to-left handled by
  reversing the image), data = synthetic lines rendered from Wikipedia + nicolingua text with Noto Sans NKo and every
  other N'Ko font found on the Macs (sizes, colors, blur, backgrounds) + `koussedia/nko-ocr-dataset` (GPL-3.0, used
  as training/eval data only, noted in PROVENANCE). Line detection on slides by projection profiles (simple layouts)
  with Vision text-rectangle detection as a fallback.
- Measurement without annotation: (1) CER on held-out koussedia lines and on held-out synthetic lines, marks counted;
  (2) on the lesson's slides: share of OCR'd words whose toned form is attested in Wikipedia/nicolingua (lexicon hit
  rate), and agreement with a second reader (Gemini via the existing June `ocr_comparison.py` prompt) on tone class.
  Report in `tone/ocr/R1-OCR-REPORT.md`. Gate for E3: lexicon hit rate >= 80% and two-reader tone agreement >= 80%.
- Baba titles (533, toned) + his nicolingua writing form the Baba toned lexicon used by the E3 vote and by the tagger's
  register adaptation.

**R1-d. N'Ko references for the eval sets + N'Ko word LM (`eval/`, `lm/`).**
- `eval/tune_nko.jsonl` (1,114) and `eval/dev_nko.jsonl` (600): id, latin, `nko_canonical` (converter with lexicon),
  and for tune also the old `nko_translit`; `eval/README.md` records the transliteration bias as a CER between the two
  columns and the af vowel-cycle history. Same ids as the pilot. Text only, in the repo.
- `labels/convert_corpus.py`: converts every Latin label source (290k pairs, kunkado, jeli, semi) to canonical N'Ko;
  outputs to GCS + manifest (jsonl, tens of MB); row counts and converter-miss rate reported.
- `lm/build_nko_lm.py`: KN3 word LM over canonical N'Ko from the same conversational text as `lm_plus2.pkl`, plus a
  second LM adding Wikipedia + nicolingua text (untoned canonical); leakage guard extended to tune/dev 5-grams, not
  only bench_D. Output pickles to GCS + manifest; perplexity on tune/dev N'Ko refs in `lm/R1-LM-REPORT.md`. Decoding
  gains are measured in R2 when an N'Ko head exists.
- `cmd_select` fp16 column (unchanged from revision 1).

### R0, phone first (free; needs GO-3 + the Mac4 Xcode tap). Unchanged from revision 1: export FastConformer (soloni)
and omniASR-CTC-300M via Core AI + Core ML 9 in fp16/w8/w4, `ios/NKoBench` XCTest on the 16 Pro Max, Instruments
traces; gate >= 99% greedy agreement, RTF <= 0.3. Add: the tone tier (BiLSTM tagger, ~10 MB) is exported and benched
on the phone too, since it ships.

### R2, bake-off (Vast, GO-4). Arms: each R0 survivor with Latin head and canonical N'Ko head; reference T1 + N'Ko
head; control: T1 + toned N'Ko head (labels = tagger-restored). Data recipe as T1. **Every arm scores:** untoned N'Ko
CER/WER on tune/dev (primary), toned N'Ko CER after the tone tier, E2 AUC using the arm's own alignments (alignment
quality feeds tone), and the toned-head arm's direct toned CER. Answers: backbone, native N'Ko head vs convert, and
factorized vs toned-head.

### R3, teacher-student (Vast). T1 pseudo-labels the remaining kunkado clips and Djoko (260 h) + Baba speech (323 h);
converted to canonical N'Ko, agreement-filtered; winner retrains. Baba/Djoko are Maninka/Bambara, so agreement
thresholds are reported per source.

### R4, app `ios/NKoListen`. Pipeline adds the tone tier after greedy CTC: tagger over the untoned string, pitch
rescoring from the same audio buffer, gbarali post-rule. Toned N'Ko on screen.

## Mohamed's taps (one batch, none blocking R1)
- Request access on Hugging Face to `sudoping01/nko-asr` and `sudoping01/nko-tts` (gated); if they hold toned
  N'Ko transcripts with audio, they become the first toned audio-paired set and E3 gets a second source.
- GO-3 (phone paired to Mac4) and the Mac4 Xcode license tap, still pending for R0.
- The 15 Baba + 27 Djoko videos never downloaded: a new YouTube download, only on his explicit go.

## Files touched (repo `nko-speech`, all text)
`docs/PLAN.md` (this), `docs/ONBOARDING.md` (steps 5, 7), `tone/{INVENTORY.md,EVAL.md,R1-TONE-REPORT.md,
prep_and_baselines.py,train_tagger.py,pitch_evidence.py}`, `tone/ocr/{render_synth.py,train_ocr.py,slides.py,
R1-OCR-REPORT.md}`, `eval/{tune_nko.jsonl,dev_nko.jsonl,README.md}`, `labels/convert_corpus.py`,
`lm/{build_nko_lm.py,R1-LM-REPORT.md}`, `artifacts/manifest.json`, `PROVENANCE.md`. Reused: `labels/latin_to_nko.py`
(`convert`, `load_attested`, `canonical_nko`), `labels/nko_lexicon.py`, Mac1 `language-plane/lm_decode.py` (KN3,
`norm_text`), `encoder-pilot/build_lm_plus.py` (leak guard pattern), `outputs/nko-normalize/nko_convention.py`,
Mac4 `nko-tone/*`, Mac5 `asr/ocr_comparison.py` (second-reader prompt only).
Machines: Mac4 for every compute step (CPU/MPS), Mac1 operator only, GCS for binaries, Vast only from R2.

## Verification
- Every merge passes the gate; each binary in `manifest.json` re-fetches with `scripts/fetch-artifacts.sh` ok.
- R1-a: a dry run of step 7 on the next merge shows `fork/main` == the tip in the merge message before the push.
- R1-b: E1 numbers reproduce from `tone/train_tagger.py` with the seed; E2 reports AUC + shuffled control on both
  sets, with the alignment and F0 cached in GCS so the number can be recomputed.
- R1-c: OCR CER on held-out koussedia + synthetic; slide lexicon hit rate and two-reader agreement printed by
  `slides.py`; gate decision recorded in the report.
- R1-d: `eval/README.md` carries the bias CER; converter miss rate per corpus; LM perplexity on tune/dev; leakage
  check prints 0 shared 5-grams with tune, dev and bench_D.
- Each report ends with "what was measured, on what, by which commit", nothing from assumption.
