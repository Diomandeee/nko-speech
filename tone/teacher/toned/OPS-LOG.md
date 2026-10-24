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
