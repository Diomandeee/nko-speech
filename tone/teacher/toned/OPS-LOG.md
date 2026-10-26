# Ops log: toned training + E2t2 run, 2026-10-23/24 (Mac4 session)

- 00:10Z pipeline2 stuck at P2_WAIT_RESEND: expect10.txt counted times.json as a frame (every lesson 1 PNG short of
  its count). Rewrote expect10.txt with the PNG counts from Mac4's frames-v2 (backup expect10.filecount.bak).
- 01:13Z first full training run OOM at ~step 60 (an eval shared the 3090). Relaunched alone.
- 04:05Z rented Vast H100 SXM, contract 57463070, $2.14/h (Mohamed approved in chat). Round 1 ran there: 0.6 s/step.
- 05:05Z moved the remaining slide OCR to the H100: pipeline2 SIGSTOPped, 3090 OCR workers stopped, last (maybe
  partial) frame of each worker dropped and re-read (raw outputs in ocr2_raw_bak/). Frames copied box to box,
  byte totals equal. Same ocr_v2.pt / lexicon / ocr.py / tone_tier.py (sha256 equal on both boxes).
  Result: 28,832 frames read on the 3090 + 30,925 on the H100, no overlap, 12 blank frames with no text lines.
  Outputs returned as ocr2_h*.jsonl (matched by pipeline2's ocr2_*.jsonl glob); pipeline2 resumed 06:25Z.
- 06:40Z audio/-H-B3Gdr8tw.mka on the 3090 was truncated (6.4 MB, 520 s decodable) while its T1 emissions were made
  from the full file (1227.6 s, sha256 637d2d4d...). The other 397 lessons match their emissions' audio sha256.
  Replaced it with Mac4's baba/audio-v2 copy (sha256 equal to the emissions') before E2t2's audio pass reached that
  lesson (0 rows for it at swap time). Truncated copy kept as audio_truncated_-H-B3Gdr8tw.mka.bak. Its 7 round-2
  clips (empty headers) were re-cut. Round-2 training relaunched 06:44Z.
- 09:10Z destroyed the H100 (57463070) from Mac4's own Vast key (~/.vast_api_key, strip whitespace) because Mac1 was
  offline; Mac1's external-action-guard still reads "active" (handoff wants "enforce") and its active-tasks.md entry is
  not updated. Both wait for Mac1.
- 09:45Z round 3: PREREG-r3.md first; data from the E2t/E2t2 aligned vowels (build_r3.py on Mac4, 10 min); rented one
  H100 SXM (57497575, Montana, $2.14/h, 384 cores) for staging and the smoke test with $4.54 of credit. The afvoices
  anchor had lived only on the destroyed boxes and was rebuilt from the pinned HF revision (same 18,006 rows).
- 10:05-11:37Z arms B, C, A ran one after another on that box (38 / 4 / 39 min). The auto-rent watcher for boxes 2
  and 3 was cancelled at 10:56Z: one box covered all arms. Deposit ($10) landed about 11:15Z.
- 11:39Z box 57497575 destroyed after both checkpoints verified on Mac4 by sha256. Credit $10.12. No instances left.
- 12:07Z round 4 (PREREG-r4.md): rented H100 NVL 57510899 (Seoul, $2.33/h; the Montana offer was not listed with
  inet_up >= 200). First launch failed because one rsync call carried two destinations and run_r4.sh never landed
  (12:25Z, fixed). Then two OOMs without gradient checkpointing (300 s batches at step 1; 100 s at step ~60, peak
  79 GB on a 93 GB card): the faster recipe was withdrawn in PREREG before any number. Final run 12:38-13:19Z on
  round 3's recipe, then evals of round 4 and round 3 A on the r4 held-out set with nko log-probs dumped.
- 13:25Z round 4 = no change (68.3 vs 68.9 marked). Lexicon rescoring ran on Mac4 CPU (rescore_lexicon.py).
- 13:28Z box 57510899 destroyed after the round-4 checkpoint verified on Mac4 (sha256 9272809a...). No instances
  left, credit $6.95. Round 4 cost about $3.10 of box time including the two OOM attempts and the failed launch.
- 14:45Z round 5 step 1: line_spot.py over all 532 lessons on Mac4 (emissions for the first 134 and slide times
  fetched from GCS; 398-lesson emissions from up-v2/emissions.tar). GO at threshold -0.464: 2,173 lines, 2.86 h,
  4.9% est. false (RESULTS-r5-step1.md). Phrase clips built on Mac4 (build_r5.py, 2,175 clips, 3.16 h with pad).
- 15:00Z step 2 pre-registered in PREREG-r5.md; train_tone.py extended (phrases as units, per-word spans, nasal mark
  kept inside its vowel span, forced alignment for phrase vowels, arm E BiGRU context layer, per-set eval). Box 1
  (H100 NVL, Seoul) runs arm D; box 2 (rented 15:03Z) gets the data box-to-box and runs arm E in parallel.
- 15:03-15:38Z box 2 (Montana H100, 57528432) needed three setup attempts: its host key changed right after first
  contact (first run did nothing), then a zsh word-splitting bug in my ssh wrapper; the third run checked each step.
- 16:20Z arm D done on box 1 (57510899), 16:26Z arm E done on box 2. Box 1 destroyed 16:26Z after D's checkpoint
  verified on Mac4 (1251ace8...). RESULTS-r5.md: E passes every pre-registered rule and becomes the reference model.
- 18:15-18:55Z phase 6a on an RTX 4090 (27.130.28.200; its direct SSH port died minutes after rental, Vast's proxy
  ssh7.vast.ai:27284 worked; all staging redone through it). Dev grid on Mac4 CPU from E's dumped log-probs. Test:
  LM helps isolated words (-3.4 CER pts), hurts sentences (+1.4); claim fails as pre-registered. Box destroyed 18:57Z.
- 19:10Z phase 6b (PREREG-r6b.md) started: a quarter of the non-held-out lessons (123, 84.9 h, 3.95 GB) chosen by
  sha256 byte 2 % 4 == 0; audio uploaded from Mac4 to an H100 via Vast's SSH proxy at the cap (~70 min of uploads
  including both checkpoints and the r4/phrase sets). Decoder: selftrain_decode.py (20 s windows, pause splits, lexicon /
  pitch / confidence filters). Then arms F (pseudo-phrases) and G (shuffled-mark control), evals of F, G, E.
- 19:10-23:40Z phase 6b on H100 PCIE 57551907 (via Vast's SSH proxy). The decoder's final summary crashed on numpy
  types in json (all segments and clips were already written); the chain would have stopped on its DECODE_DONE check,
  so it was replaced by run_r6b_after.sh (waits for the decode, rebuilds stats from segments_all.jsonl, continues).
  While doing that, `pgrep -f "bash run_r6b.sh"` matched the ssh session's own command line and killed it: use
  bracketed patterns like `[r]un_r6b` in pgrep/grep over ps. Claim failed (+1.3 vs +2.0). Box destroyed 23:47Z after
  F, G and the pseudo clips verified on Mac4 by sha256. Credit $6.56.
- 02:29-02:50Z (Oct 25) phase 7 on an A100 PCIE 40 GB (Japan, $0.34/h, 57598146): round 5 E transcribed three
  held-out lessons (134.9 min, 21,756 words, ~91% in lexicon, ~15% low-confidence tone). Box destroyed after the
  transcripts were on Mac4. Credit $6.28. Transcripts in GCS as nko-tone-p7-transcripts-20261025.
- 03:45-04:05Z Djoko pilot on an A100 PCIE (57605720). Audio from the private HF dataset (no new downloads). First run:
  the id list was built with `ls`, which Mac4's rtk wrapper rewrites with sizes, so two episodes were "missing"; and
  numpy ints broke json.dumps. Fixed (ids from the file list, explicit int()), re-run in full. Box destroyed 04:05Z.
- 10:20-15:50Z round 7 on an A100 PCIE 40 GB (Vast): 244 + 12 Djoko episodes fetched from the private HF dataset to
  Mac4 (2.98 GB) and shipped at the cap. One transient HF failure loading w2v-bert on the box (retried fine). Decode
  60 h -> 4.5 h kept; H and G trained 89 min each; evals and Djoko transcripts for H, G, E. Claim failed.
- 18:05Z round 8 (PREREG-r8.md): partial slide-line harvest. window_spot.py searches every 5-word window (stride 2) of
  every 4+-word slide line over all 532 lessons (1.22M windows) on Mac4 CPU; build_r8.py merges hits into phrases;
  orchestrate_r8.sh then applies the go rule (>= 6 h), rents an A100, aligns the phrases through round 5 E, trains arm
  I, scores I and E, pulls results, destroys the box. Self-training is closed; this is new real-label data.
- 19:49Z round 8 harvest + build done on Mac4: chosen decoy rate 0.2% (est. false 3.5%), 66,958 window hits ->
  13,412 phrases, 14.24 h (13.29 h train, 0.95 h / 865 held out), 313 lessons, 103,805 words: GO (5x round 5's 2.9 h).
  First rented box (A100 SXM4 57703676) never started (OCI shim error); the driver's dependency check logged "ok"
  without verifying, so it sat idle ~90 min. Destroyed; driver now verifies ssh, deps and chain start, and retries
  other offers. Restarted 19:50Z on A100 PCIE 57714483 (Japan, $0.34/h).
- 23:25-23:48Z round 9 setup. Mac4's own GPU (MPS) benchmarked at ~16x real time for the round-8 model (23-min lesson in
  105 s), ~21 h for all 532 lessons, so emissions stay on the rented box; Mac5 unreachable (TB5 10.0.5.2 and Tailscale).
  To cut the capped Wi-Fi upload, Mac4 re-encodes all 532 lessons to 16 kHz mono Opus 32 kbps (15 GB -> ~4.3 GB,
  PREREG-r9 amendment). Two self-inflicted stalls: `ls` output (rtk rewrites it with arrows/sizes) broke an xargs list,
  and a `while pgrep -f "upload_all.py plan_m.json"` wait loop matched its own command line and never ended (~10 min
  lost). Rules: build file lists in Python, never from `ls`; never pgrep for a string that appears in the waiting
  command itself (use a bracketed pattern or a PID). Driver started 23:48Z, A100 PCIE 57737918 (Japan, $0.34/h).
- 01:32Z round 9 attempt 1 failed at its first step: the box image had no ffmpeg (round 9's driver dropped the install
  line earlier drivers had), and the driver destroyed the box on failure, throwing away ~1.5 h of staging. Fixed: the
  driver installs and checks ffmpeg before staging, and on a chain failure KEEPS the box for repair. Relaunched 01:36Z.

## 2026-10-26 06:25Z: Djoko context check 1 (PREREG-djoko-ctx.md), Mac4 only
- Question: does knowing the speaker (ECAPA clusters per episode) make the pitch test of tone marks informative? Adds a
  positive control (865 round-8 held-out phrases, written marks), a within-segment permutation null, a position baseline,
  and episode-cluster bootstrap CIs. Normalization chosen on Baba's control only.
- transcribe.py: `--device` (MPS runs fp32: the context GRU rejects fp16 autocast), `--metrics 2` saves vowel spans and
  marks, `.flac` input. Scorer: djoko_ctx.py. Work dir: djoko-ctx/.
- Smoke on one 2-min episode (65 vowels) before the full run: pipeline works; N1's permutation null 0.59, not 0.50.
- Round 9 in parallel on Vast 57748861: emissions 532/532 EMIT_DONE; window search running (1.22M windows).
- 07:20Z Djoko context check 1 done → RESULTS-djoko-ctx.md. V1 PASS (written marks excess 0.108), V2 PASS (Djoko 0.136
  vs Baba 0.121), V3 UNVALIDATED (ECAPA clustering collapsed to 1 cluster/episode). Key: I's marks beat the written
  marks on the pitch score (0.131 vs 0.108), so pitch agreement can't measure tone accuracy; retired except as a
  collapse detector. Fixed before the final read: the missing Baba lesson lPTLJBmgjZA (broken symlink → audio-v2).
- 09:17Z Round 9 done, box 57748861 destroyed → RESULTS-r9.md: **FAIL** (J vs I: round-8 phrases +0.0, words −1.9,
  letters +0.013/+0.015). Diagnosis: N'Ko-head search links a window's words across pauses (clips 3.5 letters/s vs 6.7;
  single windows 0.61 vs 0.30 s/word; frame rate verified 40 ms). I stays the reference.
- 09:20Z GCS upload of round 9 + Djoko ctx1 (plan_n.json → manifest-entries-20261026-r9.json), background.
- 09:25Z Round 9b (PREREG-r9b.md): build_r9b.py re-cuts phrases9 at gaps > 0.44 s / vowels > 0.80 s. 2,711 pieces,
  2.09 h train (go ≥ 2.0), held-out 8.2 letters/s (gate ≥ 5.7), I's CER on held-out 0.153 (gate ≤ 0.29; was 0.511).
  train_tone.py knows round p9b. orchestrate_r9b.sh / run_r9b.sh: Vast A100 PCIE 57792768 ($0.34/h), align → J2 → eval.
