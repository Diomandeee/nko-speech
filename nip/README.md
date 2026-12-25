---
status: current
describes: [nip/]
owner_lane: nko-speech-ondevice-rebuild
---

# N'Ko Improvement Proposals (NIP-0000: index and process)

The NIPs are the doctrine this program builds on. They are short, normative (MUST / SHOULD / MAY as in NIP-0001),
and every rule names what enforces it: a file, a command, or a gate. A rule with nothing enforcing it is marked
**unenforced** until something does.

## Two series

**Inscription series, NIP-0001..0010** (written 2026-01-04, Comp-Core `docs/NIP/`, implemented by the Rust crate
`core/semantic/cc-inscription`). Constitution for N'Ko inscriptions of motion: operator sigils, evidence slices,
determinism, sessions, earned phrases, idioms, feedback, chronicles, comparison. It governs the motion lane and stays
there. Cited here by sha256, not copied:

| NIP | Title | sha256 |
|---|---|---|
| 0001 | Core Charter for the N'Ko Inscription System | 817d08b54f8b2995815484cded80fbc5c4b880f9099d083e395d67fe8a5d690b |
| 0002 | Operator Sigils and Claim-Type Semantics | c6103ed3ea651702f80f5cdc43484d1cfc6316db67baa822fbf71c121cb1fae5 |
| 0003 | Evidence Admissibility and Slice Semantics | 966fa0e7e0a73cbce7b12ca9f96b860aff4cc64010a28c5fbbdfe24c34163b14 |
| 0004 | Determinism, Canonical Serialization, and Cryptographic Commitment | 4fc091f7754904c2ff4b4a6f8d57b7e0a39709d8c42cc30ac29aca8fac0bdaa7 |
| 0005 | Session Semantics, Temporal Partitioning, and the Meaning of Occurrence | 345b3fc4cbc33080417d99deb0d93ff2513c5be161f7819b6f7dc1a670a83125 |
| 0006 | Phrase Semantics, Compression Legitimacy, and the Right to Name | d07553c0392155355360be5cba3b4d9c73b6eeb5cad4209086c8bf9bd6b13d63 |
| 0007 | Idiomization, Human-Readable Surface Language, and the Limits of Translation | 045d2e51f2377090a64a207023907ace8b0d0bf23bba24ac14a1851cc37dfc42 |
| 0008 | Learning Loops, Human Co-Interpretation, and the Discipline of Feedback | 99c13fa6416bb96bf185fe57a64402a168976a144e1739e5b968cc3e1b78da40 |
| 0009 | The Personal Chronicle Charter and the Discipline of Lived Semantics | 0b9580c5ff7e049e55b534861f38b2ba33c1a983d6b515a895f1181ec060f628 |
| 0010 | Inter-Subject Comparison, Echoes Across Lives, and the Ethics of Similarity | 2cbc8eb3368aae3be0402309c7da41ec637ed00de55158527afadf3202ec0d44 |

**Language series, NIP-0011 onward** (this directory, from 2026-10-22). Doctrine for N'Ko as a written and spoken
language in this program: speech in, toned N'Ko out. It inherits five principles from the inscription series and
restates them for language, so this series stands on its own:

- replayability: every published number and record can be recomputed from declared inputs (0001 s3, 0004);
- immutability: published records are never edited; reinterpretation is a new version (0001 s9);
- earned naming: a name exists only when evidence earns it (0006);
- surface forms carry no authority of their own (0007);
- feedback is not evidence (0008).

| NIP | Title | Status |
|---|---|---|
| [0011](NIP-0011.md) | Charter of the language program | Active |
| [0012](NIP-0012.md) | The toned target | Active |
| [0013](NIP-0013.md) | Witnesses and authority | Active |
| [0014](NIP-0014.md) | The lexicon and the right to name | Active |
| [0015](NIP-0015.md) | The representation question: N'Ko against Latin | Active (protocol; runs in R2) |
| [0016](NIP-0016.md) | Platonic good-view representation, factorized acoustic world modeling, and orthogonal alignment | Draft |

## Process

- A NIP is proposed as a file `NIP-NNNN.md` with status `Draft`, merged through the Foundry gate like any change.
- It becomes `Active` when what enforces it exists and is named in its "Enforced by" section.
- An amendment is a new NIP that says which one it amends and why. Old text is not rewritten; a superseded NIP gets
  status `Superseded by NIP-NNNN` and nothing else changes.
- Changing NIP-0011's evidence ladder, NIP-0012's two tiers, or NIP-0014's append-only rule is a fork of the
  doctrine and needs a new charter, as in NIP-0001 s12.
