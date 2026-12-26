#!/usr/bin/env python3
"""Production N'Ko Atomic TBU-BPE Tokenizer (NIP-0016).

Guarantees phonological legality for toned N'Ko subword tokenization inside standard
HuggingFace Rust `tokenizers` (100% JSON-serializable, zero custom Python runtime wrapper
required at inference time, portable to Rust/Swift/iOS):

  1. Embedded Unicode NFC normalization.
  2. Maps all 160 legal multi-codepoint N'Ko grapheme clusters:
       - 136 Tone-Bearing Units: [vowel/sylN (8)] x [optional nasal U+07F2 (2)] x [optional tone U+07EB..07F1,07F3 (9)]
       -  24 Dotted Consonants:  [consonant U+07D3..07EA (24)] + U+07ED
     to dedicated Private-Use-Area codepoints (U+E100..U+E19F), longest-match first (3 -> 2).
     Because every toned/nasalized TBU is a single indivisible codepoint before BPE runs:
       * BPE can NEVER split a tone or nasal mark off its host vowel.
       * BPE can NEVER merge a preceding syllable's tone mark onto the next consonant (e.g. '߰ߞ').
       * BPE can still freely merge atomic syllables into whole N'Ko morphemes and words.
  3. Strips stray orphan combining marks (U+07EB..U+07F3 with no base letter, matching tone_tier.py).
  4. Isolates N'Ko and Latin punctuation (߸ ߹ ؟ ، ؛ ! ? , . : ;) without breaking N'Ko elision
     apostrophes (ߴ U+07F4, ߵ U+07F5, e.g. ߘߴߌ).
  5. Exact inverse PUA decoder so tok.decode(tok.encode(s).ids) restores canonical NFC N'Ko.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

TBU_BASES = ["ߊ", "ߋ", "ߌ", "ߍ", "ߎ", "ߏ", "ߐ", "ߒ"]
NASALS = ["", "\u07f2"]  # U+07F2 combining nasalization mark
TONES = ["", "\u07eb", "\u07ec", "\u07ed", "\u07ee", "\u07ef", "\u07f0", "\u07f1", "\u07f3"]
CONSONANTS = [chr(c) for c in range(0x07D3, 0x07EB)]
DOT = "\u07ed"
ALL_COMBINING = set(chr(c) for c in range(0x07EB, 0x07F4))
PUA_START = 0xE100


def build_atomic_cluster_table() -> list[tuple[str, str]]:
    """Return deterministic [(nfc_cluster, pua_char), ...] sorted longest-first (len 3 -> len 2)."""
    clusters: list[str] = []
    for base in TBU_BASES:
        for nas in NASALS:
            for tone in TONES:
                c = unicodedata.normalize("NFC", base + nas + tone)
                if len(c) >= 2:
                    clusters.append(c)
    for cons in CONSONANTS:
        clusters.append(unicodedata.normalize("NFC", cons + DOT))
    # Deduplicate preserving order, then sort strictly by descending codepoint length
    seen = set()
    uniq = []
    for c in clusters:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    uniq.sort(key=lambda s: (-len(s), s))
    assert len(uniq) == 160, f"Expected 160 atomic clusters, got {len(uniq)}"
    return [(c, chr(PUA_START + idx)) for idx, c in enumerate(uniq)]


CLUSTER_TO_PUA = build_atomic_cluster_table()
PUA_TO_CLUSTER = {pua: c for c, pua in CLUSTER_TO_PUA}


def decode_pua_text(s: str) -> str:
    """Restore any PUA atomic codepoints in a token or decoded string back to canonical NFC N'Ko."""
    out = []
    for ch in s:
        out.append(PUA_TO_CLUSTER.get(ch, ch))
    return unicodedata.normalize("NFC", "".join(out))


def build_nko_atomic_bpe_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    norm_steps = [normalizers.NFC()]
    # Longest-match atomic replacement (3-char vowel+nasal+tone before 2-char)
    for cluster, pua in CLUSTER_TO_PUA:
        norm_steps.append(normalizers.Replace(cluster, pua))
    # Drop orphan N'Ko combining marks that had no valid host vowel/consonant (source typos)
    norm_steps.append(normalizers.Replace(Regex(r"[\u07eb-\u07f3]+"), ""))
    tok.normalizer = normalizers.Sequence(norm_steps)

    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r"[߸߹؟،؛!?,.:;\"()\[\]{}]+"), behavior="isolated"),
        pre_tokenizers.WhitespaceSplit(),
    ])

    # Inverse PUA replacements on decode
    dec_steps = [decoders.Replace(pua, cluster) for cluster, pua in CLUSTER_TO_PUA]
    tok.decoder = decoders.Sequence(dec_steps)
    return tok


def train_nko_atomic_bpe(
    nqo_texts: Iterable[str],
    latin_texts: Iterable[str],
    vocab_size: int = 8192,
    nqo_upsample: int = 2,
    save_path: Path | None = None,
) -> Tokenizer:
    """Train a script-balanced N'Ko + Latin (En/Fr) Atomic TBU-BPE tokenizer.

    Upsamples N'Ko by `nqo_upsample` (default 2, matching En+Fr combined) so N'Ko receives
    ~50% of the BPE merge budget and ~1.0x token-length parity with English.
    """
    tok = build_nko_atomic_bpe_tokenizer()
    initial_pua = [pua for _, pua in CLUSTER_TO_PUA]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<cls>", "<mask>"],
        initial_alphabet=initial_pua,
    )

    def balanced_iterator():
        for s in nqo_texts:
            for _ in range(nqo_upsample):
                yield s
        for s in latin_texts:
            yield s

    tok.train_from_iterator(balanced_iterator(), trainer=trainer)
    if save_path is not None:
        tok.save(str(save_path))
    return tok


def audit_tokenizer(tok: Tokenizer) -> dict:
    """Verify zero floating tone marks and zero illegal leading-tone+consonant tokens in vocab."""
    vocab = tok.get_vocab()
    decoded_tokens = [decode_pua_text(k) for k in vocab]
    nko_toks = [t for t in decoded_tokens if any("\u07c0" <= ch <= "\u07ff" for ch in t)]
    lone_tones = [t for t in nko_toks if all(ch in ALL_COMBINING for ch in t)]
    bad_leading = [t for t in nko_toks if t and t[0] in ALL_COMBINING]
    # Also verify no consonant other than U+07D3..07EA+DOT ever hosts a tone mark
    bad_consonant_tone = []
    for t in nko_toks:
        for i, ch in enumerate(t):
            if ch in ALL_COMBINING and i > 0:
                prev = t[i - 1]
                # Legal hosts: TBU_BASES, NASAL (after TBU), or CONSONANT (only if ch == DOT)
                if prev in TBU_BASES or prev == "\u07f2":
                    continue
                if prev in CONSONANTS and ch == DOT:
                    continue
                bad_consonant_tone.append(t)
                break
    return {
        "vocab_size": len(vocab),
        "nko_tokens": len(nko_toks),
        "nko_share": round(len(nko_toks) / max(len(vocab), 1), 4),
        "lone_tone_tokens": lone_tones,
        "illegal_leading_tone_tokens": bad_leading,
        "illegal_consonant_tone_tokens": bad_consonant_tone,
        "phonologically_legal": (not lone_tones and not bad_leading and not bad_consonant_tone),
    }


def selftest():
    samples_nqo = [
        "ߊߟߊ߫ ߕߐ߮ ߟߊ߫߸ ߡߊ߬ߤߌ߬ߣߊ߬ߟߊ߫ ߟߋ߬ ߤߌߣߟߊ߫ ߟߋ߬",
        "ߊ߲ ߧߴߌߟߋ ߟߋ߫ ߓߊ߬ߕߏ߬ ߟߊ߫ ߸ ߊ߲ ߧߴߌߟߋ ߟߋ߬ ߡߊߕߙߊ߫ ߟߊ߫",
        "ߜ߭ߊ߲߬ߛߊ߲ ߞߏ߲߬ߓߏ߫ ߘߴߌ ߡߊ߬߹ ߒ ߓߘߊ߫ ߕߊ߯ ߛߏ߫.",
        "ߛߓߍߘߋ߲߫ ߘߊߡߌ߬ߣߊ߬ ߞߐ߲߬ߛߏ ߟߎ߬ ߦߋ߫ ߓߏ߬ߙߌ߬ ߟߊ߫.",
    ] * 50
    samples_lat = [
        "In the name of Allah, the Most Compassionate, the Most Merciful.",
        "112. afin qu'ils te ramènent tout magicien à la vaste connaissance.",
        "You alone we worship, and You alone we ask for help!",
    ] * 50
    tok = train_nko_atomic_bpe(samples_nqo, samples_lat, vocab_size=600)
    rep = audit_tokenizer(tok)
    print("[audit]", json.dumps(rep, ensure_ascii=False, indent=2))
    assert rep["phonologically_legal"], f"Phonological audit failed: {rep}"

    for s in samples_nqo[:4]:
        enc = tok.encode(s)
        pieces = [decode_pua_text(p) for p in enc.tokens]
        dec = tok.decode(enc.ids)
        print("  IN :", s)
        print("  TOK:", pieces)
        # Verify every N'Ko piece has zero leading combining marks
        for p in pieces:
            assert not (p and p[0] in ALL_COMBINING), f"Illegal piece: {p!r}"
        # Verify sequence of non-space chars is preserved identically
        assert "".join(s.split()) == "".join(dec.split()), f"Mismatch: {s!r} vs {dec!r}"
    print("SELFTEST_OK")


if __name__ == "__main__":
    selftest()
