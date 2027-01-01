# Open vs. closed — Paper 1 boundary

This manifest states exactly what this release contains and what it
deliberately does not. If it is not listed under **Open**, it is not
public in this repo.

## Open (in this repository)

| Item | Location | Notes |
|---|---|---|
| Paper 1, rev3 (PDF + LaTeX source) | `paper/` | Generator-driven; see below |
| Manuscript generator | `paper/build_verified_paper.py` | Reads the receipts in `receipts/paper1-rev3/`, asserts 28/28 citation bijection, writes the `.tex`. Default receipt paths in the script point at the author's capture machine; pass your own paths (see README) |
| Primary JSON receipts (16) | `receipts/paper1-rev3/` | Verbatim run outputs; SHA-256 prefixes in paper Table 13; re-verified by `audit_receipts.py` |
| Receipt audit script | `audit_receipts.py` | Independently re-derives every headline number from the receipts |
| Atomic TBU tokenizer | `labels/nko_atomic_bpe.py` | Production tokenizer from §5.1 |
| Experiment runners (8) | `eval/` | 9B audits, Script-JEPA v1/v2, SVD bridge, PAWM unanchored/anchored/v2.3b, FastConformer student |
| Lean 4.35.0 proofs (18 theorems) | `formal/` | `NKoFormal.{AtomicTbu,CtcCollapse,UnitSphereJepa}`; zero `sorry`, standard kernel axioms only |

## Closed by design (not in this repository)

| Item | Why closed | How a replicator gets it |
|---|---|---|
| Trained checkpoints (all runs) | Large binaries; not needed to audit any number in the paper | Re-run the `eval/` scripts, or fetch by SHA-256 via the author's artifact manifest |
| Source lesson audio/video and derived speech corpora | Third-party instructional recordings; redistribution rights unknown | Re-harvest from the same public lesson sources with `labels/` + `eval/` scripts; splits are checksum-pinned in the receipts |
| GCS artifact store contents | Fleet-internal storage | Hashes are in the receipts and `PROVENANCE.md`; access is by request |
| Upstream public corpora (FLORES-200, RobotsMali `bam-asr-early`, `nicolingua`) | Their own licenses | Download from their public sources; the runners name the exact datasets/splits |
| On-device iOS app and Foundry gate internals | Separate projects, not part of Paper 1's claims | Not applicable — Paper 1 reports the student distillation *failure* (§8.1) only |
| Paper 2 multi-speaker code and receipts | Companion paper, separate release | Announced with Paper 2 |

## Gray area, stated plainly

- The receipts contain aggregate metrics only — no raw audio, no
  transcripts, no per-example predictions. Nothing in `receipts/`
  can reconstruct a training example.
- `eval/dev_nko.jsonl` / `eval/tune_nko.jsonl` from the source repo
  are **not** included: they contain example-level data.
- Environment specifics (Colab L4/A100 runs, MPS timings) are in the
  receipts as metadata; exact hardware reproduction is not claimed.
