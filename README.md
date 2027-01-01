# nko-speech

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Lean 4.35.0](https://img.shields.io/badge/Lean-4.35.0-blue)
![Paper 1](https://img.shields.io/badge/Paper1-Platonic_Tone_rev5-informational)

**Speech in, N'Ko out.** This repository contains the code, primary receipts,
and formal proofs behind a two-paper research program on tonal low-resource
speech — and the longer project it grew out of: on-device N'Ko speech
recognition on Mohamed's iPhone 16 Pro Max (Core AI, Core ML fallback).

> **New here?** Read this page for the program, then Paper 1. Every number
> in the paper re-derives from the JSON receipts in this repo with
> [`audit_receipts.py`](audit_receipts.py) — you do not have to take
> anything on trust.

## Contents

- [The research program](#the-research-program)
- [Why N'Ko is a sharp test case](#why-nko-is-a-sharp-test-case)
- [The idea in one page](#the-idea-in-one-page)
- [How the experiment works](#how-the-experiment-works)
- [How to read the paper](#how-to-read-the-paper)
- [Glossary](#glossary)
- [What "acoustic world model" means here](#what-acoustic-world-model-means-here)
- [Paper 1 — *Platonic Tone*](#paper-1--platonic-tone-january-2027)
  - [Finding 1: LLMs fail structurally, not by scale](#finding-1--llms-fail-structurally-not-by-scale)
  - [Finding 2: repair the view, and a 14.86M JEPA works](#finding-2--repair-the-view-and-a-1486m-jepa-works)
  - [Finding 3: speech and text already share a tonal geometry](#finding-3--speech-and-text-already-share-a-tonal-geometry)
  - [Finding 4: where single-speaker training reaches its limit](#finding-4--where-single-speaker-training-reaches-its-limit)
  - [Claim → evidence map](#claim--evidence-map)
- [Paper 2 — multi-speaker scaling (companion)](#paper-2--multi-speaker-scaling-companion)
- [Limits, stated plainly](#limits-stated-plainly)
- [Repository map](#repository-map)
- [Repository rules & metadata](#repository-rules--metadata)

---

## The research program

The program asks one question from several directions: **when does a model
trained on a low-resource language actually represent the language, and when
is it merely processing the artifacts of its input pipeline?**

- **Paper 1 — *Platonic Tone* (this release).** Tests the Platonic
  Representation Hypothesis on toned N'Ko text and speech. It shows a
  measurable *bad-view collapse* in frontier LLMs, repairs the text view with
  an atomic tokenizer and an isotropic JEPA, then shows the repaired text
  space already aligns with frozen speech representations under one
  closed-form rotation. It closes with two pre-registered boundary runs that
  delimit the scope of single-speaker fine-tuning.
- **Paper 2 — multi-speaker acoustic world modeling (companion).** Takes the
  limit Paper 1 reached and removes its cause: unlabeled multi-speaker Maninka and
  Bambara audio, a JEPA trained on the unit sphere (with the boundedness
  guarantee proved in Lean), and evaluation against zero-shot Whisper. Its
  receipts are already in [`eval/receipts/`](eval/receipts/); the manuscript
  follows separately.
- **The on-device project (R0–R4).** Encoder export and on-device bench (R0),
  labels/eval sets/word LM (R1), GPU training (R2/R3), iOS app (R4) — the
  engineering arc that produced the frozen speech baseline Paper 1 builds on.

## Why N'Ko is a sharp test case

N'Ko (Unicode U+07C0–U+07FF, created by Solomana Kanté in 1949 for the
Manding continuum — Maninka, Bambara, Jula, Mandinka) writes tone, length,
and nasalization as combining diacritics on vowels. Change the mark and you
change the word; hundreds of frequent minimal pairs differ only in tone, and
spoken pitch follows phrase-level downstep (terracing).

That makes the tokenizer part of the experiment. Mainstream subword
tokenizers allocate almost no merges to N'Ko and fall back to UTF-8 bytes,
splitting tone marks from their vowels *before any model layer runs*. If the
Platonic Representation Hypothesis is right — representations align when each
pipeline preserves the shared structure, and diverge when it doesn't — then
N'Ko should show both halves cleanly: collapse under byte fallback, alignment
once the view is repaired. It does.

## The idea in one page

Large models represent text and speech as vectors — lists of numbers in which
similar meanings should end up nearby. The **Platonic Representation
Hypothesis** (Huh et al., 2024) predicts that models trained on different
modalities or languages converge toward *the same* geometry, up to a rotation:
if two encoders both capture the structure of the world, their internal
spaces should be alignable by turning one of them, with no retraining.
Balestriero & LeCun (2026) turned that prediction into a theorem for
Joint-Embedding Predictive Architectures (JEPAs): encoders trained to predict
one view of a scene from another align up to rotation **when the views are
good** — when each view preserves the structure being represented.

Paper 1 tests both halves of that statement on a script where the "view" can
be destroyed before the model ever runs. A tokenizer is the observation
pipeline for text. If it shreds a tone-bearing unit into disconnected bytes,
the structural invariant (which vowel carries which tone) is gone from the
input, and no depth, width, or training compute downstream can restore it.
That is a **bad view**, and the paper's central measurement is that everything
downstream of a bad view fails in exactly the ways the theory predicts:
diffuse activations, near-zero retrieval, representations that will not rotate
into alignment — even against controls that contain no language at all.

Repair the pipeline — keep each tone-bearing unit atomic — and the same
measurements flip. A 14.86M-parameter JEPA then aligns with English at 54.75%
raw retrieval, and a frozen speech encoder and the repaired text encoder turn
out to be related by a single rotation worth +7.52 points of tone accuracy.
The experiment is designed so the theory can lose at every step: there are
negative controls (a cipher with no pretraining exposure), positive controls
(French), calibration/test splits that keep alignment honest, and
pre-registered gates that decide in advance what counts as success.

## How the experiment works

Five stages, in the order the paper runs them. Each stage's outputs are JSON
receipts in [`receipts/paper1-rev3/`](receipts/paper1-rev3/); the claim →
evidence map under Paper 1 below pairs every stage with its exact files.

1. **Activation profiling (is the failure structural?).** Run three open
   model families (Qwen3-8B, Qwen2.5-7B, Mistral-7B) over 100 parallel
   English/N'Ko sentence pairs and measure per-layer entropy, L2 norm,
   sparsity, and kurtosis. If only one model failed, it would be a checkpoint
   quirk. All three fail the same way.
2. **Controlled geometric audit (can a frontier model rotate into alignment?).**
   Qwen3.5-9B-4bit over 700 human-written toned sentence pairs, five views per
   sentence (English target, French positive control, substitution-cipher
   negative control, untoned and toned N'Ko), five layers. Alignment is an
   orthogonal Procrustes rotation fit **only** on a 400-sentence calibration
   split and evaluated on 300 held-out sentences, so a high-dimensional
   rotation cannot memorize its way to a passing score.
3. **Text-view repair (does fixing the pipeline fix retrieval?).** Train an
   atomic-TBU tokenizer and a dual-granularity EMA Script-JEPA with SIGReg
   isotropy on 139,734 parallel pairs, with a v1 ablation (broken tokenizer,
   unscaled regularization) to separate the two levers.
4. **Zero-training cross-modal alignment (do speech and text already agree?).**
   Freeze both encoders, fit one SVD rotation on calibration TBUs, and probe
   tone accuracy on held-out phrases. No gradient updates anywhere — if the
   gain appears, the geometry was already there.
5. **End-to-end acoustic model + boundary runs (does it survive contact with
   real training, and where does it stop?).** PAWM-JEPA over two seeds on
   three held-out speech splits and 120 unseen Bambara speakers, followed by
   two pre-registered boundary runs (frozen-anchor warmup; on-device student
   distillation) whose gates were written down before they ran.

## How to read the paper

The PDF in [`paper/`](paper/) is a conventional 14-page research paper
(9 sections, references, 5 appendices). A first read can go:

| Step | Read | Question it answers |
|---|---|---|
| 1 | Abstract + §1 (contributions list) | What was claimed, in one page |
| 2 | §3, Tables 2–3, Figures 1–3 | How bad is the LLM failure, measured how? |
| 3 | §5, Table 5, Figure 4 | What does the repair change, number by number? |
| 4 | §6, Table 6 | What does "aligns with zero training" actually mean here? |
| 5 | §7, Table 7 | End-to-end speech results — including the complete table, caveats included |
| 6 | §7.7–§8, §9 | Where the method's scope ends, and what Paper 2 takes up |
| 7 | §2.4 + Appendix D → Table 13 | What is machine-checked, and what are the receipt hashes behind each claim? |

Appendices A–C are the full audit trail (every layer, every supervision
stage, every telemetry point); Appendix E is a one-page reproducibility
checklist. Readers short on time can stop after step 4 and lose nothing
essential.

## Glossary

- **Tone-bearing unit (TBU)** — a vowel (or syllabic nasal) together with its
  tone, length, and nasalization marks. In N'Ko the marks are separate Unicode
  codepoints, which is exactly what byte-fallback tokenizers split apart.
- **Bad view / good view** — an observation pipeline that destroys / preserves
  the structural invariant a representation is supposed to capture (here: the
  text pipeline, via tokenization).
- **JEPA** — Joint-Embedding Predictive Architecture: an encoder trained to
  predict the representation of one view from another, rather than to generate
  tokens. **SIGReg** is the Epps–Pulley characteristic-function regularizer
  that pushes embeddings toward an isotropic Gaussian (LeJEPA).
- **Procrustes alignment** — the closed-form orthogonal rotation that best maps
  one embedding space onto another. Fit on calibration data only; reported on
  held-out data.
- **R@1 / R@5 ("recall at k")** — fraction of queries whose correct match is
  in the top 1 / top 5 nearest neighbors. Chance R@1 here is 1/300 = 0.0033.
- **Effective rank (erank)** — spectral measure of how many dimensions a
  representation actually uses. Collapse shows up as erank shrinking toward
  the number of classes.
- **CER** — character error rate. **CTC** — connectionist temporal
  classification, the standard loss for unsegmented speech-to-text.
- **EMA target encoder** — a slowly averaged copy of the encoder that provides
  prediction targets, stabilizing JEPA training.
- **Minimal pair / minority recall** — word pairs differing only in tone, and
  recall on the less frequent member of the pair. The hardest, most honest
  tone metric in the paper.
- **Frozen / zero-training** — encoder weights are not updated; only a
  closed-form rotation (SVD) is computed. Any gain is therefore geometric,
  not learned.

## What "acoustic world model" means here

Most world-model work predicts future video frames. The acoustic analogue —
Paper 2's subject, introduced in Paper 1 §7 — predicts future *latent* speech
representation: mask a span of syllables (120–480 ms, long enough to contain
phrasal downstep) and predict its embedding from context, with the tone and
segmental subspaces kept separate and the tone subspace regularized toward
isotropy. Whether that prediction is physically meaningful is tested on the
waveform itself: on unseen Bambara speakers, predicted tone transitions
sharpen measured F₀ terraced contrast by 25.4%. A model cannot fake that
number with better posteriors; the pitch has to actually be there.


## Paper 1 — *Platonic Tone* (January 2027)

*Fixing Bad-View Collapse in Low-Resource Tonal Scripts via Isotropic
Joint-Embedding Predictive Architectures.* Mohamed Diomande, independent
researcher. Source and generator in [`paper/`](paper/); built deterministically
from the receipts (`python3 build_verified_paper.py` + 3× `pdflatex`, citation
bijection 28/28).

### Finding 1 — LLMs fail structurally, not by scale

Cross-family activation profiling (Qwen3-8B, Qwen2.5-7B, Mistral-7B; 100
parallel pairs each) shows the same directional failure everywhere: N'Ko
activation entropy +0.78 to +1.22 bits over English, mean L2 norms 2.67–3.59×
lower. Fifty-five circuit-duplication variants on Qwen3-8B produced zero gain
— depth cannot recover information the input view already destroyed.

The controlled audit (Qwen3.5-9B-4bit, 700 human-written toned sentence pairs,
French as positive control, a deterministic English substitution cipher as
negative control) makes the failure precise:

| Measurement | Toned N'Ko | Cipher (negative ctrl) | French (positive ctrl) |
|---|---|---|---|
| Tokens / sentence (tax vs English) | 138.49 (**5.39×**) | 56.67 (2.21×) | 37.78 (1.47×) |
| Raw retrieval R@1 | **0.0033 — exact chance** | 0.0067–0.0167 | 0.20–0.81 |
| PCA-256 Procrustes R@1, L16–L32 | **0.0933–0.1467** | 0.3367–0.5233 | 0.7133–0.8167 |

Even after a supervised rotation fit on separate calibration data, toned
N'Ko performs **2.40–5.23× worse than a meaningless cipher**. And the tone
marks are not noise: at every layer, toned N'Ko keeps 31–70% higher effective
rank than tone-stripped N'Ko. The pipeline scrambles real structure; it does
not remove it.

### Finding 2 — repair the view, and a 14.86M JEPA works

Two components, both small:

1. **Atomic tone-bearing-unit tokenization** (`labels/nko_atomic_bpe.py`).
   Every legal multi-codepoint N'Ko cluster (vowel + nasalization + tone/length
   mark, 160 clusters) maps bijectively to one Private Use Area codepoint
   before BPE. Audits: 0 lone-tone tokens, 0 illegal leading-tone tokens,
   0 consonant–tone splits, 100% round-trip (500/500 held-out sentences),
   0.976× English token parity. The core 112-element algebra is proved
   bijective in Lean (§2.4 of the paper).
2. **Dual-granularity Script-JEPA** (`eval/run_p4_script_jepa.py`): 14.34M
   inference encoder, 14.86M trainable with predictors, EMA target encoder,
   trained on 139,734 human-written parallel pairs with scale-invariant
   Epps–Pulley isotropy (SIGReg, after Balestriero & LeCun's LeJEPA).

Result: raw cross-lingual R@1 **0.0033 → 0.5475 (164×)** with >600× fewer
parameters than the 9B model; Procrustes R@5 0.8450; N'Ko effective rank
8.09 → 27.76 (0.9039 parity with English). The v1 ablation (broken tokenizer,
unscaled regularization: 0.3875 raw R@1, erank 8.09) shows both levers matter.

### Finding 3 — speech and text already share a tonal geometry

Freeze a two-tier w2v-BERT 2.0 speech encoder (512-D) and the Script-JEPA
(256-D), fit **one closed-form orthogonal rotation** $R^\star_{\text{tone}} \in O(64)$
by SVD on 26,663 calibration TBUs, and change zero weights
(`eval/run_p3_rtone_alignment.py`):

- Marked-tone probe accuracy: **78.53% → 86.05% (+7.52 pp)** on 9,234 held-out TBUs
- Residual-logit fusion: **83.10% (+4.57 pp)**, no regression on all-TBU accuracy
- Utterance-level retrieval is real but weaker (O(256): R@1 0.0191 vs chance
  0.0012) — alignment lives at syllable/TBU granularity, exactly where tone is

A residual-anchored acoustic world model (PAWM-JEPA) then internalizes that
geometry end-to-end: over two seeds it improves strict marked-TBU accuracy and
untoned CER on all three held-out splits (isolated words +15.60 pp strict tone,
−5.41 pp CER), and transfers zero-shot to 120 unseen Bambara speakers
(+2.79 pp lexicon validity, +25.4% sharper physical F₀ terraced contrast —
measured on waveforms, not model outputs).

### Finding 4 — where single-speaker training reaches its limit

Two pre-registered boundary runs close the paper and delimit the scope of
single-speaker fine-tuning:

- **Frozen-anchor warmup (v2.3b)** on 13.29 h of single-speaker speech:
  phrasal drift eliminated, isolated-word CER halved (29.86% → 15.30%), but the
  tonal subspace measured **erank 5.70/64 against a pre-registered gate of
  ≥16**; task cross-entropy drove the residual gate γ from 0.15 to 0.0400 even
  at zero weight decay. Seed 2 was skipped by pre-registered discipline.
- **On-device student:** a 94.45M FastConformer distilled by pure CTC-KL from
  random init produced blank emissions (CER ≈ 1.0) — over 85% of teacher
  frames are blank, so joint CTC + tone supervision is required alongside
  distillation. Paper 2's line takes that up.

Speaker diversity, not further tuning of the same run, is the missing
ingredient — that is the subject of Paper 2.

### Claim → evidence map

| Paper claim | Receipt | Runner |
|---|---|---|
| Cross-family entropy/L2 gaps | `qwen3_8b.json`, `qwen25_7b.json`, `mistral_7b.json` | `eval/brainscan_v3_mlx.py` |
| 5.39× tax, chance retrieval, cipher control | `brainscan_v3_p1b_qwen35_9b_nicolingua.json` (+ FLORES-200 check) | `eval/brainscan_v3_p1b_mlx.py` |
| Atomic tokenizer audits (0 splits, 0.976×) | `gate_p4_v2_script_jepa_result.json` (`tokenizer_audit`) | `labels/nko_atomic_bpe.py` |
| Script-JEPA v1/v2 retrieval & erank | `gate_p4_script_jepa_result.json`, `gate_p4_v2_script_jepa_result.json` | `eval/run_p4_script_jepa.py` |
| SVD bridge +7.52 pp, utterance retrieval | `gate_p3_v2_rtone_result.json` | `eval/run_p3_rtone_alignment.py` |
| PAWM two-seed table (all metrics, caveats incl.) | `closure_stage1_dual_metrics.json`, `closure_stage2_seed2.json` | `eval/run_p2_v22_anchored_jepa.py` |
| Unanchored ablation | `gate_p2_prod_seed1_result.json` | `eval/run_p2_pawm_jepa.py` |
| v2.3b falsification (gate fail, γ→0.04) | `gate_p2_v23_seed1_v23b_result.json` | `eval/run_p2_v23_anchored_jepa.py` |
| Student blank-emission result | `closure_stage4_p5_student.json` | `eval/distill_p5_ane_fastconformer.py` |
| 18 Lean theorems, zero `sorry` | `formal/NKoFormal/*.lean` (SHA-256 in paper Table 13) | `lake build` in `formal/` |

Receipts live in [`receipts/paper1-rev3/`](receipts/paper1-rev3/). Verify all
of the above in one command:

```bash
python3 audit_receipts.py receipts/paper1-rev3 receipts/paper1-rev3 formal/NKoFormal
# → ALL PASS
```

## Paper 2 — multi-speaker scaling (companion)

Paper 1 ends at the limit of single-speaker training. Paper 2 removes that
limit: JEPA training
on unlabeled multi-speaker Maninka and Bambara, latent prediction constrained
to the unit sphere — where the [0, 4] distance bound is proved in Lean 4
(`formal/NKoFormal/UnitSphereJepa.lean`, first proved for Paper 1) — and
evaluation on unseen speakers against zero-shot Whisper-small. The verbatim
receipts are committed in [`eval/receipts/`](eval/receipts/); the manuscript
and its own release follow Paper 1.

## Limits, stated plainly

From §9 of the paper, unabridged in spirit: all supervised tone benchmarks
come from **one primary speaker** (the Bambara test is a 120-clip label-free
probe, not an annotated benchmark); minority-tone recall remains depressed
despite headline gains; two secondary metrics (3.58× wall-clock, +0.837 st
terracing) rest on run logs rather than serialized JSON; v2.3b is
single-seed by pre-registered design. The paper reports strict and lenient
metrics side by side precisely so diacritic erasure cannot hide in an
aggregate.

## Repository map

| Path | Contents |
|---|---|
| [`paper/`](paper/) | Paper 1 rev3 LaTeX source + programmatic generator |
| [`receipts/paper1-rev3/`](receipts/paper1-rev3/) | Paper 1's 16 primary JSON receipts |
| [`eval/`](eval/) | Experiment runners, eval sets, and committed receipts (incl. Paper 2's) |
| [`labels/`](labels/) | Atomic TBU tokenizer, lexicon, corpus conversion |
| [`formal/`](formal/) | Lean 4.35.0 `NKoFormal` proofs (Paper 1 §2.4) |
| [`lm/`](lm/) · [`tone/`](tone/) · [`lexicon/`](lexicon/) | Word LM, tone analyses, lexicon |
| [`artifacts/manifest.json`](artifacts/manifest.json) | Checkpoints/packages by SHA-256 (fetched, never committed) |
| [`OPEN_CLOSED_MANIFEST.md`](OPEN_CLOSED_MANIFEST.md) | What is open in this repo, what is closed by design, and why |
| [`CITATION.cff`](CITATION.cff) · [`LICENSE`](LICENSE) | Citation metadata · MIT (code) |

**Prior work this builds on:** Huh et al. (2024), the Platonic Representation
Hypothesis · Balestriero & LeCun (2026), *Proving and Improving the Platonic
Representation Hypothesis with JEPAs* — [arXiv:2610.39302](https://arxiv.org/abs/2610.39302)
· Wang et al. (2026), Probability-Guided Reasoning —
[arXiv:2612.29759](https://arxiv.org/abs/2612.29759) · Seamless Communication
et al. (2023), w2v-BERT 2.0 · Costa-jussà et al. (2022), FLORES-200 ·
Diarra et al. (2025), RobotsMali/bam-asr-early · Vydrin (2016), tonal
inflection in Mande languages.

---

## Repository rules & metadata

<details>
<summary>Internal rules (click to expand)</summary>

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
