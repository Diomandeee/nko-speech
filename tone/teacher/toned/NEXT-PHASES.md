# Toned N'Ko recognizer: state after 2026-10-24 and the next phases

Written 2026-10-24 16:40Z on Mac4 for whoever picks this up (Mac1 session, ops session, or a fresh Mac4 session).
Everything below is on disk under `~/Developer/nko-speech-work/` (Mac4) and in GCS; nothing is in the git repo yet
except what the ops session gated from `up-v2/manifest-entries-20261024*.json` (main c7530b6 carries rounds 1-4).

## 1. What is proven (all pre-registered, all on lessons the model never saw)

| Claim | Evidence | File |
|---|---|---|
| Baba's slide tone marks follow his pitch | E2t2 PASS: AUC 0.665/0.663, cross-word null 0.506/0.504, contrast 67.7/64.8% on 198 new lessons | `e2t2/E2T2-VERDICT.md` |
| A per-vowel classifier hears his tone | Round 3 A: 68.3% marked-vowel tone acc vs tagger 64.0%, CTC 62.8%; round 4 replicate 68.3% | `RESULTS-r3.md`, `RESULTS-r4.md` |
| Explicit pitch input is unnecessary | Round 3 A (no F0) = B (F0) within noise | `RESULTS-r3.md` |
| More isolated words do not help | Round 4, +29% words: no change | `RESULTS-r4.md` |
| Whole-sentence supervision is what moves it | Round 5 E: sentences 85.2% (from 68.2%), sentence CER 0.098 (from 0.194), words 69.8% (from 68.9%) | `RESULTS-r5.md` |
| The context layer keeps isolated words safe | Arm D without it: words 66.9% | `RESULTS-r5.md` |
| N'Ko training does not change Latin | Latin-only control = N'Ko+Latin on afvoices and Kunkado dev | `RESULTS-latin-control.md` |
| Baba reads ~1.4% of his slide lines verbatim | line_spot over 532 lessons at 5% false | `RESULTS-r5-step1.md` |

Reference model: **round 5 arm E** = `nko-tone-r5-E-20261024` (GCS checkpoints/, Mac4 `up-v2/r5/tone_r5_E_step4000.pt`,
sha256 abd627216c1caac4...). Single speaker (Baba): every number means "Baba's tone".

## 2. Assets

GCS root: `gs://fleet-backup-648527652351/projects/nko-speech/<kind>/<name>/<sha256[:12]>/<file>`. Manifest entries
(name, sha256, bytes, gs, source) for everything below: `up-v2/manifest-entries-20261024.json` (all), split files
`-r3r4.json` (gated by ops as f692bc9) and `-r5.json` (uploading at the time of writing; send its path to the ops session).

| Kind | Name | What |
|---|---|---|
| checkpoints | nko-tone-r5-E-20261024 | **reference**: w2v-BERT + latin/nko CTC heads + BiGRU context + 4-class tone head (`arm: E`) |
| checkpoints | nko-tone-r5-D-20261024 | same without context layer |
| checkpoints | nko-tone-r3-A-20261024 | previous reference (words only) |
| checkpoints | nko-tone-r3-B / r4 / nko-toned-r2 / nko-toned-r1 / nko-latin-control | history |
| datasets | baba-tone-r5-phrases-20261024 | 2,175 read-aloud sentences (clips, aligned vowel spans, line_spot rows) |
| datasets | baba-tone-r4-clips-20261024 | 33,789 word clips with vowel spans + F0 tracks (r4 set, the word training set) |
| datasets | baba-tone-r3-clips-20261024 | 26,248-word subset (r3) |
| datasets | baba-v2-slide-spot-t1 / baba-v2-lesson-ocr / baba-v2-t1-emissions | 398 new lessons: word hits, OCR rows, T1 log-probs |
| datasets | baba-slide-spot-t1 / baba-t1-emissions / baba-lesson-times (20261023) | first 134 lessons, same |
| eval | nko-tone-r5-eval / r4-eval / r3-eval / r3-box-misc / nko-latin-control-eval / baba-v2-e2t2 / nko-tone-run-docs | every eval JSON, per-item hypotheses, dumped nko log-probs (`logits_E.npz` = E on both held-out sets), logs, PREREG/RESULTS |

Mac4 working copies: `train-toned/r4/` (words), `train-toned/r5/phrases/` (aligned index after `align-phrases`),
`train-toned/r5/lines/` (all line rows, 532 lessons), `train-toned/eval-r{1..5}/`, `stage-r5/` (emissions + slide
times for all 532 lessons, 3 GB, regenerable from GCS), `baba/audio` + `baba/audio-v2` (all 532 lessons' audio, 15 GB).
Held-out split, fixed forever: lessons with `sha256(lesson_id)[0] % 10 == 0` (27 word lessons, 18 phrase lessons).

## 3. Code (uncommitted on Mac4; ops copies into `tone/teacher/` with imports repointed)
- `repo-next/tone/teacher/train_tone.py`: `train` (arms A-E), `eval` (per-set scores, `--dump-logits`), `align-phrases`.
- `train-toned/build_r3.py`, `build_r4.py` (word sets from E2t/E2t2 `teacher_tbus.jsonl`), `build_r5.py` (phrase clips),
  `line_spot.py` (whole-line alignment with decoys), `rescore_lexicon.py` (CTC prefix beam + written_lexicon.txt),
  `run_arm.sh`, `run_r4.sh`, `run_r5.sh` (box-side chains), `up-v2/upload_all.py` + `throttle_up.py` (GCS at 1800 KB/s
  with md5 check and manifest entries).
- Scorer semantics that matter: aligned-vowel tone accuracy (edit-align hypothesis letters to reference letters,
  compare the 4-class tone on aligned vowels; class -1 vowels ignored); the pre-registered untoned CER counts
  spaces, which penalizes correct word spacing; report the spaces-removed CER alongside (RESULTS-r5.md).

## 4. Rules that stay fixed
Write the pre-registration before any number; last checkpoint is scored, never picked on held-out numbers; held-out
lessons never train; no human annotation; no HF release; nko-speech commits only through the Mac1 gate (never from
Mac4); Vast key only as a curl header (`~/.vast_api_key` on Mac4, strip whitespace; `~/.config/vastai/vast_api_key`
on Mac1), never printed; no tokens on boxes; Mac4 uploads capped at 1800 KB/s, never relayed through Mac1; every result
to GCS with sha256 manifest entries; destroy boxes when their data is verified on Mac4; no em dashes in copy.
Mohamed approved H100 rentals for this work (ask before renting anything else or spending above ~$10 per step).

## 5. Gotchas that cost time today
- zsh does not word-split `$CMD args`: use shell functions or `eval` for ssh wrappers.
- rsync takes one destination; two in one call silently misfiles.
- A fresh Vast container can change its SSH host key within a minute of first contact; if `ssh` says host key
  verification failed, `ssh-keygen -R '[ip]:port'` and reconnect. Check the box actually has your files before relying on it.
- A 93 GB H100 NVL cannot run this model without gradient checkpointing at 100 s batches (peak 79 GB then spikes);
  300 s batches OOM at step 1. Stay at 100 s + checkpointing (~0.6-0.7 s/step, 4000 steps = 45 min), or get a bigger card.
- Vast's `/api/v0/users/current/` sometimes returns non-JSON; retry.
- The afvoices Latin anchor (10.8 h) lives on no Mac; rebuild it on each box with `train_toned.py prep-anchor
  --labels train-toned/af_labels.jsonl --shards 10 --test 1000` (7 min on an H100 box).
- One lesson's audio on a box was truncated once (`-H-B3Gdr8tw`); verify audio sha256 against the emissions' stored sha.

## 6. Next phases, in order

### Phase 6a: DONE 18:55Z (RESULTS-r6a.md). Letters-only LM + classifier: passes on isolated words (CER 0.340 ->
0.306, exact words 25% -> 35%), fails on sentences (0.100 -> 0.114). Greedy + classifier stays the reference decoder for
continuous speech; the LM path is for isolated-word inputs only. The N'Ko letters LM (`lm/nko_letters6.pkl`) and
`lm_beam.py` are in GCS (nko-tone-r6a-decoder-20261024). Original plan kept below for the record.

### Phase 6a (as planned): one decoder for letters and marks (CPU + 10 min GPU, ~$1)
Lexicon-constrained letters (rescore_lexicon.py gave -2 CER points on round 3) plus the classifier's marks on the chosen
hypothesis. Needs a `--lexicon` option in `train_tone.py eval`: beam over the nko head, pick the best in-lexicon
hypothesis within the margin, derive spans from that path, classify, compose. Pre-register: on both held-out sets,
untoned CER (spaces removed) and marked-vowel tone acc vs E greedy; pass = CER better by >= 0.01 with tone not worse
by more than 0.5. Risk: the lexicon has 189K toned forms but phrases contain words outside it (66-70% of single-word
hyps found a lexicon word; sentences will be lower), so per-word fallback to greedy is required.

### Phase 6b: DONE 23:40Z (RESULTS-r6b.md). Claim FAILS as pre-registered: on a quarter of the lessons (123, 84.9 h)
the filters kept 5.69 h; F (+ pseudo-phrases) reached 86.5% on sentences vs E 85.2 (+1.3, bar +2.0) and 72.4% on words
vs 69.8 (but word letters CER 0.366 vs 0.337). Control G with shuffled marks collapsed to 55%, so pseudo-marks carry
signal, just not enough. Do not scale this recipe to the other three quarters. E stays the reference; F kept as the best
isolated-word tone model. Original plan kept below.

### Phase 6b (as planned): self-training on the unlabelled ~400 h (step 3 of PREREG-r5; ~1.5 h GPU, ~$8)
Decode all 532 lessons with E (chunked, 20-30 s windows), keep segments that pass three independent filters:
(1) lexicon agreement of the letters, (2) per-vowel pitch agreement of the predicted marks with F0 (the E2t2 machinery:
high above / low below the window median by a margin), (3) model confidence (mean max-prob). Pre-register the filter
thresholds and the expected yield before decoding. Train E's recipe on words + phrases + pseudo-phrases; controls: E
itself, and the same run with the pseudo-labels' marks shuffled within class counts (tests whether the marks or just
the audio help). Pass: held-out sentences >= E + 2.0, words >= E - 1.0, both controls below. Pitfall: confirmation of
E's own habits; the pitch filter is what makes it more than that.

### Phase 6c: a second voice (blocked on data)
Checked 16:45Z: `datasets/nicolingua-0005-nqo` (c684e5728858) is toned N'Ko **text** (19 files from
mdoumbouya/nicolingua-0005-nqo-nmt-resources, CC BY-SA 4.0, incl. 12 MB of Baba Mamadi Diane's writing), not speech.
It feeds phase 6a (below), not 6c. No toned N'Ko speech from another speaker exists in our assets. Options, all
Mohamed's call: (a) find another N'Ko teacher's lesson videos with slides and run the same slide-to-speech pipeline
(zero annotation, same method; the hit rate depends on how much they read aloud); (b) have one other fluent reader
record a few hundred of the existing slide lines (new data collection, not annotation of existing audio; cheap, but
read speech only); (c) accept "Baba's tone" as the claim for now. Until one of these exists, every number is single-speaker.

Addendum for 6a: the nicolingua text (plus `written_lexicon.txt`, 189K forms) supports a toned N'Ko character or word
n-gram LM for decoding, which should beat the lexicon-only rescoring, and it is Baba-domain text for the Baba test.

### Phase 7: DONE 2026-10-25 02:50Z (p7/README.md). Three held-out lessons transcribed end to end by round 5 E
(134.9 min, 21,756 words, ~91% in lexicon, ~15% low-confidence tone), sent to Mohamed to read; read-aloud lines come out
close to the slide text. Next: Mohamed's reading decides what to fix. Original plan kept below.

### Phase 7 (as planned): whole-lesson transcription (product shape, ~1 h GPU)
VAD or fixed windows over a full lesson, E end to end, output toned N'Ko with per-vowel tone confidence and the
lexicon flag per word; produce 3 lessons for Mohamed to read. This is the first artifact a reader can judge, and the
first place the 85% sentence number meets reality (explanatory speech, not read lines).

### Round 7 (2026-10-25 15:50Z): Djoko multi-speaker self-training. FAILS (RESULTS-r7.md)
244 Djoko episodes decoded, 4.5 h kept by lexicon + confidence. Djoko pitch agreement 55.2% vs E 56.1%; Baba tone -1.1
(words) and -1.4 (sentences). Self-training is closed on both Baba (6b) and Djoko (r7). Next tone gains need labels from
outside the model: (a) other N'Ko teachers' slide lessons run through the same slide-to-speech pipeline; (b) a small
toned Djoko test set from a fluent reader (human annotation, Mohamed's call). E stays the reference model.

### Round 8 (started 2026-10-25 18:05Z): partial slide-line harvest (PREREG-r8.md)
The next real-label source inside existing data: every 5-word window of every slide line, decoy-calibrated, merged into
phrases. One-lesson smoke: 724 window hits at 4.3% est. false vs 170 whole-line hits there in round 5. Go if >= 6 h of
phrases; then arm I = round 5 E's recipe on words + all phrases, judged on the round-5 phrase set and a new held-out set.

### Parked
- Faster recipe (bigger batches / no checkpointing): needs >93 GB or activation offload; worth ~2x on an H200.
- Recovering the 23% of word hits dropped for an unvoiced vowel: done in round 4, no gain; closed.
- MALIBA benchmark: prediction CSVs exist for T1 / r1 / r2 / control (`eval-r2/bench_*.csv`); submission is a public
  post and needs Mohamed's word.

## 7. Open items outside this work
- Mac1 `external-action-guard` stays on "active" (Mohamed's call, 2026-10-24).
- Round-5 manifest entries file for the ops session: `up-v2/manifest-entries-20261024-r5.json` (after uploads finish).
