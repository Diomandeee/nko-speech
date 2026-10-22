---
status: current
describes: [docs/PLAN.md, tone/, tone/ocr/]
owner_lane: nko-speech-ondevice-rebuild
---

# Lineage: the older N'Ko work and how it feeds this repo (2026-10-22)

Everything below was found by reading the files, not from memory notes alone. Paths are exact. "Measured" means a
number exists in a results file; "specified" means a document describes it and no code or number backs it.

## Where the older work lives

| What | Where | Copies |
|---|---|---|
| nko-brain-scanner, full tree (papers, experiments, pipeline, 3.3 GB) | Mac5 `/Volumes/HD2/nko-brain-scanner/nko-brain-scanner/` (no `.git`) | GitHub `Diomandeee/nko-brain-scanner` has 763 paths but **not** `paper/final/`, `neologism_generator.py`, `neologism_candidates.json`, `ankataa_with_nko.json`. Mac1 `~/Desktop/nko-brain-scanner` is a stub. Archived to GCS 2026-10-22, see below. |
| N'Ko core library (`nko` package: morphology, phonetics, transliterate) | Mac5 `~/Desktop/Desktop - Mac5/NKo/` | Mac1 `~/Desktop/NKo` is gone; `coinage_lane.py` and `neologism_generator.py` import it. Archived with the above. |
| cc-inscription (Rust, ~17k lines src, ~386 inline tests) | Mac1 `~/Desktop/Comp-Core/core/semantic/cc-inscription` | GitHub `Diomandeee/Comp-Core` |
| NIP-0001..0010 (inscription constitution, written 2026-01-04) | Mac1 `~/Desktop/Comp-Core/docs/NIP/` | Comp-Core git |
| MAOE router + coinage lane | `~/Developer/.worktrees/Comp-Core/a1-multicam-extrinsics/experiments/agp_mlx/asr_bridge/` (commit 551c26c4) | Not on Comp-Core main or GitHub |
| Program documents | `~/Documents/Codex/2026-10-16/help-me-unstuck-my-terminal/outputs/NKO-PROGRAM-V2-2026-10-20.md`, `NKO-PROGRAM-B-HYPOTHESES-2026-10-20.md`; `~/Desktop/NKO-CANONICAL-HANDOFF-2026-10-15.md`; `~/Desktop/MAOE-NKo-Technical-Architecture.md` | |
| Smaller repos | GitHub `learnnko` (tone-mark lesson, validator range U+07EB..07F3), `nko-keyboard-ai` (README claims tone marking, code not inspected), `nko-code-comments` (proverbs), `jeli-nko`, `nko`, `sound-sigils`, `sigil-composer` | |

## The NIPs and cc-inscription, in one paragraph

NIP-0001..0010 define a controlled N'Ko technical register for motion: ten operator sigils (ߛ stabilize, ߜ disperse,
ߕ transition, ߙ return, ߡ dwell, ߚ oscillate, ߞ recover, ߣ novel, ߠ place shift, ߥ echo), basins with governed
split/merge/retire, hash-chained versioned lexicons, phrases that are named only when they earn it by frequency,
compression and predictive gain across independent sessions (NIP-0006, "the language grows at the speed of truth"),
and idioms that are reversible surface labels with no authority of their own (NIP-0007). cc-inscription implements
claims, detectors, surface rendering, canonical CBOR hashing, basin lifecycle, the versioned lexicon chain,
reinterpretation, phrase mining with a gain gate, and ontology operations. It has no tone, speech or Bayesian code;
NIP-0001 7.3 allows a posterior only as a summary of logged statistics. Idiom generation (NIP-0007), learning loops
(0008) and the chronicle (0009) are specified only.

## Vocabulary and coinage: what exists

| Artifact | Count | Tone marks | Note |
|---|---|---|---|
| `pipeline/data/dictionary/ankataa_dictionary_20260319.json` | 2,101 entries, Latin | none | scraped from dictionary.ankataa.com, no license recorded |
| `pipeline/data/dictionary/ankataa_with_nko.json` | 2,101 | 1,068 entries carry a mark | marks come from a transliteration pass, not human tone labels (only 25 Latin sources mark tone) |
| `pipeline/data/neologism_candidates.json` | 2,046 generated, 1,974 valid, 72 collisions | **none** | 36 Manding roots + 10 sigils + 8 suffixes (-la place, -li agent, -na tool, -ya quality, -den diminutive, -ma possessor, -ba habitual, -lan act); domains general 1,169, inscription 782, ~25 technology/medicine/education/governance |
| `pipeline/data/meaning_seed_v1.jsonl` | 3,925 rows (1,956 attested + 1,969 rule-derived) | 1,376 marks | meaning_en, nko, latin, ipa, status, source |
| Comp-Core `cc-cognitivetwin-bridge/tutor/lexicon.json` | 2,208 "atoms" | 424 entries | code and concept labels transliterated, not Manding vocabulary |

The coinage gate in `coinage_lane.py` checks against the 2,101-entry Ankataa list only. This repo now has a
189,237-type toned written lexicon (Wikipedia + nicolingua) and a text tone tagger (9.73% wiki / 7.23% Baba TBU error).

## Hypothesis ledger (status as of today)

| Hypothesis | Status | Evidence |
|---|---|---|
| Tone can be restored from text alone | **Measured, holds** | `tone/R1-TONE-REPORT.md` E1 |
| Written tone is audible in our speech recordings | **Measured, fails the gate** (AUC 0.58 / 0.53 vs 0.65; signal above shuffle) | `tone/R1-TONE-REPORT.md` E2; consistent with brain-scanner `acoustic_gate/TECHNICAL-REPORT.md` and the FAC receipt (0 admissible speech packets) |
| N'Ko slides can be read with marks | **Measured, holds** (80.2% lexicon hit, 91.4% marked-tone agreement) | `tone/ocr/R1-OCR-REPORT.md` |
| Bijective script gives N'Ko CER <= Latin CER | **Refuted as stated** (pilot: N'Ko +0.66 CER worse in the same model; Paper 4 Latin 31.43 vs N'Ko 32.75, one seed) | Program v2 III.1 |
| Trajectory bias helps | **Measured, small** (+0.34 CER, mostly a position prior) | Program v2, V8 matrix |
| TAR, FAC as an ASR objective, LLM string proposer | **Measured null** | V8; `acoustic_gate/TECHNICAL-REPORT.md` |
| Missing foreign phonemes compose from N'Ko features | **Specified** (9 of 12 by hand), no audio test | memory `nko-featural-composition-2026-06-01` |
| N'Ko as universal phonemic substrate | **Coverage probe measured** (91 / 59 / 43%), transfer untested | memory `nko-universal-substrate-coverage-2026-06-01` |
| Sigils as Manding consonant roots; embodied vocabulary | **Untested** | `paper/paper_proposals_april2026.md` |
| Sigil compression 2.8x vs BPE | **Measured, not invertible** | `blog/experiments/experiment-d-sigil-compression.md` |
| N'Ko as writable interlingua | **Failed with an LLM** (0/20), seq2seq not built | Program v2 |
| Gated correction keeps a bad proposer harmless | **Measured** (ungoverned +15.94 pp, gated +0.14 pp, 500 rows) | `paper/current/nko_phonemic_substrate_paper.md` |

## Is N'Ko a better representation than Latin? (the Computational Inscription question)

"Computational Inscription" is the name the October 2026 research digests use for the program; its architectural
claim is that a representation should preserve the native distinctions of what it encodes instead of flattening
them. Its formal spec is NIP-0001..0010 plus cc-inscription. For speech, the measured record is:

| Experiment | N'Ko | Latin | Source |
|---|---|---|---|
| F, unseen words: seen-word CER -> unseen-word CER (gap) | 16.09 -> 53.90 (+37.81) | 15.05 -> 56.51 (+41.46) | final Paper 4 (`paper/final/04-agp-deployment/paper.tex`, "historical"), single seed |
| H, full data on unseen words (recovery) | 40.15 (13.75 pp) | 42.73 (13.78 pp) | same |
| Same-snapshot low-LR ablation | 31.38 | 31.66 | `docs/handoffs/nko-research-program-closeout-2026-05-03.md` |
| Paper 4 headline matrix | 32.75 | 31.43 | Program v2 III.1, single seed |
| w2v-BERT pilot, same model | 13.66 | 12.86 | Program v2 |

Seen words: Latin is equal or better. Unseen words: N'Ko is about 2.6 pp better, one seed, in both F and H.
That is the whole advantage measured so far.

**Why it is small, and where the real test is.** In every one of these runs the N'Ko labels were deterministic
transliterations of the Latin labels: same information, zero tone marks (all ~296k labels), and the af vowel
swap. So the comparison only tested character segmentation (one letter per phoneme instead of digraphs), not a
richer representation. The distinction N'Ko writes and Latin practice drops is tone: Ankataa analysis puts Latin
Bambara tone unmarked in 98.8% of entries, while about 83% of N'Ko Wikipedia words carry a mark (tone/INVENTORY.md). No experiment has yet
compared a toned N'Ko target with Latin, because no toned labels existed. This repo's tone tier (tagger + OCR) is
the first path to one. The fair version of the question, for R2: same backbone, two seeds, matched buckets,
human references, (a) Latin vs canonical untoned N'Ko (repeats F and H with the vowel fix), and (b) the toned
output scored on what Latin cannot carry: tone-class error and minimal pairs that differ only in tone.

Dropped from the program (measured null, not to be cited as results): TAR and FAC as ASR objectives.

## What carries into this repo

1. **NIP-0006 as the coinage rule.** A coined word is admitted only with logged evidence: no clash with the
   189k toned written lexicon or Baba's OCR'd lexicon (tone included, so a coinage cannot collide with an attested
   word that differs only in tone), a tone pattern proposed by the tagger, and a versioned, hash-chained word list
   (the cc-inscription `VersionedLexicon` design). The 1,974 untoned candidates are hypotheses until they pass that.
2. **Toned coinages.** `neologism_candidates.json` has no tone marks, which is the same gap the speech labels had.
   Running the tagger over the candidates gives each a proposed tone tier with a confidence.
3. **Ankataa N'Ko as a check, not a source.** Its marks are machine-converted, so it is not tone ground truth.
4. **Featural edit cost** (`experiments/acoustic_gate/featural_edit.py`) makes a tone change a one-feature edit;
   relevant if a tone corrector is built in R4.
5. **Governed correction** (the AGP numbers) is the precedent for gating the R4 pitch rescoring step.
6. **Superseded, do not reuse:** the 2026-02 `NKo/core/morphology/morphology/tone_engine.py` (Mac5 library) names
   ߭ "falling" (it is short rising, U+07ED) and treats an unmarked vowel as "mid (default)", which NIP-0012 forbids;
   the same library labels U+07F0/07F1 as unassigned. `tone/tone_tier.py` replaces it.
7. **Not carried:** the motion sigils as linguistic units, TAR, FAC as an ASR objective, the string-level LLM
   proposer, z_t claims. They stay in their own lanes (MotionMix / research), not in this repo's results.

## Open from the older program

- Matched N'Ko vs Latin test (two seeds, matched buckets, human references): the R2 bake-off answers it.
- A Manding speaker reading toned N'Ko (the real tone test): blocked on recordings, E2b pre-registered in `tone/EVAL.md`.
- `nko-keyboard-ai` tone marking vs the tagger on held-out wiki: not run.
- What an unmarked vowel means: unsettled; E2 exploratory hints unmarked pitches like high.

## Archive

Mac5 HD2 was the only full copy of nko-brain-scanner. Archived 2026-10-22 to
`gs://fleet-backup-648527652351/projects/nko-speech/archive/legacy-20261022/nko-brain-scanner-hd2.tar` (2.53 GiB,
sha256 25595f22..., verified by read-back; manifest `legacy-nko-brain-scanner-hd2-20261022`). Not redistributable as
a dataset: the Ankataa scrape has no license recorded.

Not yet archived: the Mac5 N'Ko library (`~/Desktop/Desktop - Mac5/NKo`, 64,698 files, over 3.8 GB even without
node_modules and build folders). The first attempt was stopped; the 10.8 MB `mac5-nko-lib.tar` in the same folder is
a truncated partial and is not in the manifest. It needs a run on Mac5 itself (tar to its own disk, then upload), not a
stream through Mac1.
