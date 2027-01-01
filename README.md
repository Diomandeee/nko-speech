# nko-speech

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Lean 4.35.0](https://img.shields.io/badge/Lean-4.35.0-blue)
![Paper 1](https://img.shields.io/badge/Paper1-Platonic_Tone_rev3-informational)

**Speech in, N'Ko out** — on-device tonal speech recognition for N'Ko, a living
right-to-left tonal script of the West African Manding continuum, plus the
research program behind it: two papers on why frontier models fail on toned
low-resource scripts, and how to repair the view they see.

> **New here? Start with Paper 1 below.** Everything it claims is
> re-derivable from the receipts in this repo — no trust required.

---

## Paper 1 — *Platonic Tone* (January 2027)

A 9B LLM scores at exact random chance on toned N'Ko and, after alignment,
still loses to a substitution cipher. The cause is upstream: its tokenizer
shreds each tone-bearing unit into byte fragments before layer 1. An atomic
tokenizer plus a 14.86M-trainable JEPA fixes the view — and one zero-training
SVD rotation then aligns frozen speech and text.

|  | Qwen3.5-9B | Script-JEPA (14.86M trainable) |
|---|---|---|
| Tokenizer | byte fallback — **5.39×** English tokens | atomic tone-bearing units — **0.98×** |
| Raw retrieval R@1 | **0.0033** (chance, 1/300) | **0.5475** (164×) |
| Aligned retrieval R@1 (L16–L32) | 9.3–14.7% vs 33.7–52.3% cipher | Procrustes R@5 84.50% |
| Speech↔text SVD rotation | — | tone accuracy **78.53% → 86.05%** |

**Verify it yourself (30 seconds, no training):**

```bash
python3 audit_receipts.py receipts/paper1-rev3 receipts/paper1-rev3 formal/NKoFormal
# → ALL PASS
```

**Browse the release:**

- 📄 Paper source & generator — [`paper/`](paper/)
- 🔢 Primary JSON receipts (16) — [`receipts/paper1-rev3/`](receipts/paper1-rev3/)
- ✅ Independent audit script — [`audit_receipts.py`](audit_receipts.py)
- 🧮 Experiment runners — [`eval/`](eval/) · tokenizer — [`labels/nko_atomic_bpe.py`](labels/nko_atomic_bpe.py)
- ◆ Lean 4.35.0 proofs (18 theorems, zero `sorry`) — [`formal/`](formal/)
- 🔓/🔒 What is open vs. closed, and why — [`OPEN_CLOSED_MANIFEST.md`](OPEN_CLOSED_MANIFEST.md)
- 📚 Citation — [`CITATION.cff`](CITATION.cff)

What broke is in the paper too: on single-speaker speech the tonal subspace
collapses (erank 5.70/64 vs a ≥16 gate) — that failure is Paper 2.

---

## The project

Speech-to-N'Ko on Mohamed's iPhone 16 Pro Max (Core AI, Core ML fallback),
rebuilt from scratch in phases: **R0** encoder export + on-device bench ·
**R1** labels, N'Ko eval sets, word LM · **R2/R3** GPU training ·
**R4** iOS app.

<details>
<summary><strong>Repository rules & metadata</strong> (click to expand)</summary>

- **Code lands through the Foundry gate** (base repo `nko-speech`, namespace
  foundry-staging). GitHub `Diomandeee/nko-speech` is only a fast-forward
  mirror of gated main.
- **Text only in git** (gate limit: 8 MiB per merge). Checkpoints, Core ML/Core
  AI packages, audio and parquet live in artifact storage, are listed in
  `artifacts/manifest.json`, and are fetched with `scripts/fetch-artifacts.sh`,
  which verifies SHA-256 and size.
- **Reused code** is imported file by file, with source path and SHA-256
  recorded in `PROVENANCE.md`.
- Run the repo-hygiene ratchet at the end of each chunk (foundry
  `tools/repo-hygiene/boundary.py`). Every plan doc carries doc-status
  front matter.

```yaml
status: current
describes: [scripts/, artifacts/manifest.json]
verified_commit: seed
owner_lane: nko-speech-ondevice-rebuild
```

</details>
