#!/usr/bin/env python3
"""NIP-0015(b) Spoken Minimal-Pair Evaluation & NIP-0016 E2-Terraced F0 Scorer.

Zero hand annotation. Builds the attested tonal minimal-pair inventory directly from
N'Ko Wikipedia (nqowiki_words.json) via tone/tone_tier.py, then scores held-out
ASR hypotheses (e.g. Round 8 Arm I vs Round 5 Arm E) on:
  1. Overall attested minimal-pair exact tone accuracy (segment-matched & end-to-end).
  2. Majority-prior accuracy (unigram text baseline = 0% on minority forms).
  3. Minority-form recall (true acoustic tone discriminability where text prior fails).
  4. Multi-character / content-word minimal pairs (excluding 2-char particles).
  5. Utterance-level bootstrap 95% confidence intervals.
  6. Optional E2-terraced local adjacent opposite-tone F0 contrast when F0 tracks exist.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tone"))
import tone_tier as TT


def is_nko_word(w: str) -> bool:
    return any(ch in TT.TBU for ch in w) and all(TT.NKO(ch) or ch in TT.DROP for ch in w)


def tokenize_nko(text: str) -> list[str]:
    out = []
    for tok in text.split():
        cleaned = "".join(ch for ch in TT.nfc(tok) if TT.NKO(ch) and ch not in TT.DROP)
        if cleaned and any(ch in TT.TBU for ch in cleaned):
            out.append(cleaned)
    return out


def build_minimal_pair_inventory(
    words_json: Path,
    min_count: int = 5,
    min_ratio: float = 0.05,
    marked_only: bool = True,
) -> dict[str, dict]:
    """Group attested N'Ko words by segment tier -> tonal variants."""
    raw = json.loads(words_json.read_text(encoding="utf-8"))
    by_seg: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for w, cnt in raw:
        if cnt < min_count:
            continue
        w_norm = TT.written_norm(w)
        if not is_nko_word(w_norm):
            continue
        seg, labs = TT.decompose(w_norm)
        if marked_only and not any(l not in ("", TT.ELIDE) for l in labs):
            # Keep unmarked form only if marked_only=False; when marked_only=True, require >=1 tone mark
            continue
        by_seg[seg][w_norm] += int(cnt)

    inv = {}
    for seg, counter in by_seg.items():
        if len(counter) < 2:
            continue
        ranked = counter.most_common()
        top_w, top_c = ranked[0]
        kept = [(w, c) for w, c in ranked if c >= min_count and (c / top_c) >= min_ratio]
        if len(kept) >= 2:
            inv[seg] = {
                "majority": kept[0][0],
                "variants": {w: c for w, c in kept},
                "n_tbus": TT.tbu_count(seg),
                "seg_len": len(seg),
            }
    return inv


def align_words_by_seg(ref_words: list[str], hyp_words: list[str]) -> list[tuple[str, str | None]]:
    """Needleman-Wunsch / Levenshtein alignment of ref and hyp words using segment-tier equality."""
    r_segs = [TT.decompose(w)[0] for w in ref_words]
    h_segs = [TT.decompose(w)[0] for w in hyp_words]
    n, m = len(ref_words), len(hyp_words)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r_segs[i - 1] == h_segs[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if r_segs[i - 1] == h_segs[j - 1] else 1):
            pairs.append((ref_words[i - 1], hyp_words[j - 1] if r_segs[i - 1] == h_segs[j - 1] else None))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            pairs.append((ref_words[i - 1], None))
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def bootstrap_ci(hits_per_utt: list[tuple[int, int]], n_boot: int = 1000, seed: int = 42) -> list[float]:
    valid = [(h, t) for h, t in hits_per_utt if t > 0]
    if not valid:
        return [0.0, 0.0]
    arr = np.array(valid, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    sampled = arr[idx]
    rates = sampled[:, :, 0].sum(axis=1) / np.maximum(sampled[:, :, 1].sum(axis=1), 1.0)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def score_hyps_file(hyps_path: Path, inv: dict[str, dict], field: str = "classifier") -> dict:
    rows = [json.loads(line) for line in hyps_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_set = collections.defaultdict(list)
    for r in rows:
        by_set[r.get("set", "all")].append(r)
        by_set["all_combined"].append(r)

    summary = {}
    for sname, srows in sorted(by_set.items()):
        total_mp = 0
        seg_matched = 0
        exact_all = 0
        exact_matched = 0
        prior_matched = 0
        min_total = 0
        min_exact = 0
        content_matched = 0
        content_exact = 0
        content_min_total = 0
        content_min_exact = 0
        utt_exact_matched = []
        utt_min_exact = []
        top_pairs = collections.Counter()

        for r in srows:
            ref_ws = tokenize_nko(r.get("ref", ""))
            hyp_ws = tokenize_nko(r.get(field, ""))
            aligned = align_words_by_seg(ref_ws, hyp_ws)
            u_m_hit, u_m_tot = 0, 0
            u_min_hit, u_min_tot = 0, 0
            for rw, hw in aligned:
                rseg, rlabs = TT.decompose(rw)
                entry = inv.get(rseg)
                if not entry or rw not in entry["variants"]:
                    continue
                total_mp += 1
                is_minority = rw != entry["majority"]
                is_content = entry["seg_len"] >= 3 or entry["n_tbus"] >= 2
                top_pairs[rseg] += 1
                if hw is None:
                    continue
                seg_matched += 1
                u_m_tot += 1
                _, hlabs = TT.decompose(hw)
                ok = (rlabs == hlabs)
                if ok:
                    exact_matched += 1
                    exact_all += 1
                    u_m_hit += 1
                if rw == entry["majority"]:
                    prior_matched += 1
                if is_minority:
                    min_total += 1
                    u_min_tot += 1
                    if ok:
                        min_exact += 1
                        u_min_hit += 1
                if is_content:
                    content_matched += 1
                    if ok:
                        content_exact += 1
                    if is_minority:
                        content_min_total += 1
                        if ok:
                            content_min_exact += 1
            utt_exact_matched.append((u_m_hit, u_m_tot))
            utt_min_exact.append((u_min_hit, u_min_tot))

        summary[sname] = {
            "n_utts": len(srows),
            "n_mp_tokens": total_mp,
            "n_seg_matched": seg_matched,
            "seg_match_rate": round(seg_matched / max(total_mp, 1), 4),
            "mp_tone_acc_seg_matched": round(exact_matched / max(seg_matched, 1), 4),
            "mp_tone_acc_ci95": bootstrap_ci(utt_exact_matched),
            "mp_tone_acc_e2e": round(exact_all / max(total_mp, 1), 4),
            "unigram_majority_prior_acc": round(prior_matched / max(seg_matched, 1), 4),
            "n_minority_matched": min_total,
            "minority_recall": round(min_exact / max(min_total, 1), 4),
            "minority_recall_ci95": bootstrap_ci(utt_min_exact),
            "n_content_matched": content_matched,
            "content_mp_tone_acc": round(content_exact / max(content_matched, 1), 4),
            "n_content_minority": content_min_total,
            "content_minority_recall": round(content_min_exact / max(content_min_total, 1), 4),
            "top_5_segs": top_pairs.most_common(5),
        }
    return summary


def eval_terraced_f0(aligned_jsonl: Path) -> dict:
    """NIP-0016 E2-terraced: adjacent opposite-tone local F0 transitions (H->L vs L->H)."""
    rows = [json.loads(line) for line in aligned_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    hl_diffs, lh_diffs = [], []
    n_with_f0 = 0
    for r in rows:
        cls_list = r.get("cls", [])
        vowels = r.get("vowels", [])
        if len(cls_list) != len(vowels):
            continue
        prev_c, prev_f0 = None, None
        for c, v in zip(cls_list, vowels):
            f0 = v.get("f0_mean")
            if f0 is None or c not in (1, 2):  # 1=high, 2=low
                prev_c, prev_f0 = None, None
                continue
            n_with_f0 += 1
            if prev_c is not None and prev_c != c:
                diff = float(f0) - float(prev_f0)
                if prev_c == 1 and c == 2:
                    hl_diffs.append(diff)
                elif prev_c == 2 and c == 1:
                    lh_diffs.append(diff)
            prev_c, prev_f0 = c, float(f0)
    if not hl_diffs and not lh_diffs:
        return {"status": "NO_F0_TRACKS_IN_FILE", "n_vowels_with_f0": n_with_f0}
    hl_arr = np.array(hl_diffs, dtype=np.float64)
    lh_arr = np.array(lh_diffs, dtype=np.float64)
    return {
        "status": "OK",
        "n_vowels_with_f0": n_with_f0,
        "n_HL_transitions": len(hl_arr),
        "HL_drop_acc": round(float((hl_arr < 0).mean()), 4) if len(hl_arr) else None,
        "HL_mean_delta_st": round(float(hl_arr.mean()), 4) if len(hl_arr) else None,
        "n_LH_transitions": len(lh_arr),
        "LH_rise_acc": round(float((lh_arr > 0).mean()), 4) if len(lh_arr) else None,
        "LH_mean_delta_st": round(float(lh_arr.mean()), 4) if len(lh_arr) else None,
        "terraced_contrast_st": round(float(lh_arr.mean() - hl_arr.mean()), 4) if len(hl_arr) and len(lh_arr) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words-json", required=True, help="Path to nqowiki_words.json")
    ap.add_argument("--hyps-I", required=True, help="Path to eval_I_hyps.jsonl (Round 8 Arm I)")
    ap.add_argument("--hyps-E", default="", help="Optional path to eval_E_hyps.jsonl (Round 5 Arm E)")
    ap.add_argument("--aligned-jsonl", default="", help="Optional phrases8_index_aligned.jsonl for E2-terraced")
    ap.add_argument("--min-count", type=int, default=5)
    ap.add_argument("--out", default="nip0015b_r8_baselines.json")
    args = ap.parse_args()

    inv_marked = build_minimal_pair_inventory(Path(args.words_json), min_count=args.min_count, marked_only=True)
    inv_all = build_minimal_pair_inventory(Path(args.words_json), min_count=args.min_count, marked_only=False)
    print(f"[inventory] nqowiki attested minimal-pair segment types: marked_only={len(inv_marked)}, incl_unmarked={len(inv_all)}")

    out = {
        "inventory": {
            "source": str(Path(args.words_json).name),
            "min_count": args.min_count,
            "n_marked_only_mp_segs": len(inv_marked),
            "n_all_mp_segs": len(inv_all),
        },
        "arms": {},
    }

    for label, path_str in [("round8_I", args.hyps_I), ("round5_E", args.hyps_E)]:
        if not path_str:
            continue
        p = Path(path_str)
        out["arms"][f"{label}_classifier_marked_mp"] = score_hyps_file(p, inv_marked, field="classifier")
        out["arms"][f"{label}_ctc_marked_mp"] = score_hyps_file(p, inv_marked, field="ctc")
        out["arms"][f"{label}_classifier_all_mp"] = score_hyps_file(p, inv_all, field="classifier")

    if args.aligned_jsonl:
        out["e2_terraced"] = eval_terraced_f0(Path(args.aligned_jsonl))

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== NIP-0015(b) SPOKEN MINIMAL-PAIR BASELINES (marked-only inventory, N={len(inv_marked)} seg types) ===")
    print(f"{'Arm / Head':<26} | {'Set':<12} | {'N_mp':>5} | {'MP_Acc':>6} | {'Prior':>6} | {'MinRec':>6} | {'CntMin':>6}")
    print("-" * 86)
    for arm_key in ["round5_E_classifier_marked_mp", "round8_I_ctc_marked_mp", "round8_I_classifier_marked_mp"]:
        if arm_key not in out["arms"]:
            continue
        for sname in ["sentences", "phrases8", "p8", "words", "all_combined"]:
            if sname not in out["arms"][arm_key]:
                continue
            m = out["arms"][arm_key][sname]
            print(
                f"{arm_key:<26} | {sname:<12} | {m['n_seg_matched']:5d} | "
                f"{m['mp_tone_acc_seg_matched']:6.3f} | {m['unigram_majority_prior_acc']:6.3f} | "
                f"{m['minority_recall']:6.3f} | {m['content_minority_recall']:6.3f}"
            )
    print(f"\n[done] Wrote {args.out}")


if __name__ == "__main__":
    main()
