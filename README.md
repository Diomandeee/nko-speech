---
status: current
describes: [scripts/, artifacts/manifest.json]
verified_commit: seed
owner_lane: nko-speech-ondevice-rebuild
---

# nko-speech

Speech in, N'Ko out, on Mohamed's iPhone 16 Pro Max (Core AI, Core ML fallback). Rebuilt from scratch.

Plan: phases R0 (encoder export + on-device bench), R1 (labels, N'Ko eval sets, word LM), R2/R3 (GPU training), R4 (iOS app).

## Rules

- **Code lands through the Foundry gate** (base repo `nko-speech`, namespace foundry-staging). GitHub `Diomandeee/nko-speech` is only a fast-forward mirror of gated main.
- **Text only in git** (gate limit: 8 MiB per merge). Checkpoints, Core ML/Core AI packages, audio and parquet go to `gs://fleet-backup-648527652351/projects/nko-speech/<datasets|checkpoints|coreml|eval>/<name>/<sha256[:12]>/<file>`. They are listed in `artifacts/manifest.json` and fetched with `scripts/fetch-artifacts.sh`, which verifies sha256 and size.
- **Reused code** is imported file by file, with source path and sha256 recorded in `PROVENANCE.md`.
- Run the repo-hygiene ratchet at the end of each chunk (foundry `tools/repo-hygiene/boundary.py`). Every plan doc carries doc-status front matter.

## Paper 1 public release (Platonic Tone, rev3)

The paper, its programmatic generator, the 16 primary JSON receipts,
the receipt-audit script, and the Lean 4.35.0 proofs for
*Platonic Tone* (Diomande, Jan 2027) are in this repo:
`paper/` (source + generator), `receipts/paper1-rev3/`,
`audit_receipts.py`, `formal/`. Start with
`OPEN_CLOSED_MANIFEST.md` — it states exactly what is open here and
what is closed by design (checkpoints, source audio/video).
Verify every headline number: `python3 audit_receipts.py receipts/paper1-rev3 receipts/paper1-rev3 formal/NKoFormal`
