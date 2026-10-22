# Provenance

One line per file imported from older work: `<repo path> <- <source machine:path> sha256 <hex> (<date>)`.

Sources expected: Mac1 `~/Documents/Codex/2026-10-16/help-me-unstuck-my-terminal/outputs/encoder-pilot` (not a git repo), Mac5 `/Volumes/HD2/nko-brain-scanner/nko-brain-scanner` (June harness, Swift NKORanker).

## R1 tone and LM imports (2026-10-22)

- `lm/lm_decode.py` <- mac1:~/Documents/Codex/2026-10-16/help-me-unstuck-my-terminal/outputs/language-plane/lm_decode.py sha256 2cf63426b71cf4a309a30da203e0b38997ea159611d646276320bd4da00f19ba (2026-10-22, verbatim; identical copy on mac4 lm/)
- `tone/tagger.py` adapted from mac4:~/Developer/nko-tone/prep_and_baselines.py sha256 d3f80ef021b4d1c8bd743a98694e46a1a914a1bfe392db843bdd9ddc70395c29 and train_tagger.py sha256 b1ae09645f1c3862c243da105eb8645485577eb553d4cc01db95a7dd09db9148 (2026-10-22: same BiLSTM, new segment-tier input, TBU labels, Baba split; originals in GCS nko-tone-v1-20261020)
- `labels/convert_corpus.py`: `norm()` and the `EXTRA` source pins follow mac1 encoder-pilot/train_w2vbert.py (same sha as mac4 lm/train_w2vbert.py, 39,545 bytes)
- `eval/tune_nko.jsonl`, `eval/dev_nko.jsonl`: ids and Latin from mac4:~/Developer/nko-encoder-pilot/lm/tune_index.jsonl and dev_refs.jsonl
- Fonts used by `tone/ocr/ocr.py` (not in the repo): Noto Sans NKo (macOS Supplemental), Noto Sans NKo Unjoined (google/fonts ofl/notosansnkounjoined, sha256 9da7c2cd…), Conakry (evertype.com/fonts/nko/ConakryFont.zip sha256 e23dcd1f…, OFL 1.1)
- OCR eval data (not in the repo): koussedia/nko-ocr-dataset @59f24828, NKO-OCR-dataset.zip sha256 5c67a7b7c7381a833dd520ec719994b5175e6d32c55b3cd384e900821c7758af, GPL-3.0, used for evaluation only
