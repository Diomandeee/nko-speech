# Provenance

One line per file imported from older work: `<repo path> <- <source machine:path> sha256 <hex> (<date>)`.

Sources expected: Mac1 `~/Documents/Codex/2026-10-16/help-me-unstuck-my-terminal/outputs/encoder-pilot` (not a git repo), Mac5 `/Volumes/HD2/nko-brain-scanner/nko-brain-scanner` (June harness, Swift NKORanker).

## R1 tone and LM imports (2026-10-22)

- `lm/lm_decode.py` <- mac1:~/Documents/Codex/2026-10-16/help-me-unstuck-my-terminal/outputs/language-plane/lm_decode.py sha256 2cf63426b71cf4a309a30da203e0b38997ea159611d646276320bd4da00f19ba (2026-10-22, verbatim; identical copy on mac4 lm/)
- `tone/tagger.py` adapted from mac4:~/Developer/nko-tone/prep_and_baselines.py sha256 d3f80ef021b4d1c8bd743a98694e46a1a914a1bfe392db843bdd9ddc70395c29 and train_tagger.py sha256 b1ae09645f1c3862c243da105eb8645485577eb553d4cc01db95a7dd09db9148 (2026-10-22: same BiLSTM, new segment-tier input, TBU labels, Baba split; originals in GCS nko-tone-v1-20261020)
- `labels/convert_corpus.py`: `norm()` and the `EXTRA` source pins follow mac1 encoder-pilot/train_w2vbert.py (same sha as mac4 lm/train_w2vbert.py, 39,545 bytes)
- `eval/tune_nko.jsonl`, `eval/dev_nko.jsonl`: ids and Latin from mac4:~/Developer/nko-encoder-pilot/lm/tune_index.jsonl and dev_refs.jsonl
- Fonts used by `tone/ocr/ocr.py` (not in the repo; OCR v1 used these three, OCR v2 all seven in `tone/ocr/FONTS.md` with sha256): Noto Sans NKo (macOS Supplemental), Noto Sans NKo Unjoined (google/fonts ofl/notosansnkounjoined, sha256 9da7c2cd…), Conakry (evertype.com/fonts/nko/ConakryFont.zip sha256 e23dcd1f…, OFL 1.1)
- OCR eval data (not in the repo): koussedia/nko-ocr-dataset @59f24828, NKO-OCR-dataset.zip sha256 5c67a7b7c7381a833dd520ec719994b5175e6d32c55b3cd384e900821c7758af, GPL-3.0, used for evaluation only

## Doctrine, lexicon and legacy (2026-10-22)

- `nip/README.md` cites the inscription series NIP-0001..0010 from Comp-Core `docs/NIP/` (Mac1 ~/Desktop/Comp-Core, written 2026-01-04) by sha256; nothing is copied. NIP-0011..0015 are new.
- `lexicon/registry.py`: the version chain follows the design of cc-inscription's `VersionedLexicon` (Comp-Core `core/semantic/cc-inscription/src/lexicon/`, genesis / evolve / verify_chain); reimplemented in Python, no code copied.
- Coinage input (not in the repo): `neologism_candidates.json` <- mac5:/Volumes/HD2/nko-brain-scanner/nko-brain-scanner/pipeline/data/neologism_candidates.json sha256 34f080ef70383db5c4e44faa7baff4b62999c3f3f5f213adb12acbc7010bd83f (generator 1.0.0, 2026-04-15; its N'Ko has the e/o vowel swap, so `registry.py coin` re-derives N'Ko from `word_latin`)
- Legacy archive (GCS, manifest `legacy-nko-brain-scanner-hd2-20261022`; the Mac5 N'Ko library is not archived yet, see docs/LINEAGE.md): the only full copy of nko-brain-scanner was Mac5 HD2; archived with `._*` and `.DS_Store` excluded. The Ankataa scrape inside has no license recorded: archive only, not redistributed.

## Teacher alignment (2026-10-23)

- Acoustic model: T1, our own w2v-BERT 2.0 Bambara Latin CTC fine-tune (base `facebook/w2v-bert-2.0`, MIT), trained
  in `~/Developer/nko-encoder-pilot` (not in this repo) on afvoices, kunkado and jeli data; checkpoint
  `run_T1/final.pt` sha256 0a4c0a09364472084867d2151f41575b8384c4aceeed77b6f3695b11f097bc95 (Mac4). Not yet in the
  manifest.
- Run on a rented Vast.ai RTX 3090 (instance 57298202, destroyed after the run). Inputs reached it by scp only; no
  credentials were placed on the host.
- Outputs: manifest `baba-lesson-times-20261023`, `baba-t1-emissions-20261023`, `baba-slide-spot-t1-20261023`.
