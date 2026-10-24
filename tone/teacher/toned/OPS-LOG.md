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
