#!/usr/bin/env python3
"""NIP-0016 Gate P1: Brain Scanner v3 on MLX Qwen3.5-9B-4bit (zero download on Mac5).

Tests Procrustes Rotatability vs. Dimensional Collapse across 4 matched conditions on
parallel FLORES-200 dev (N=997):
  1. eng_Latn   (English anchor)
  2. bam_Latn   (Latin Bambara)
  3. nqo_Nkoo   (Canonical untoned N'Ko from bam_Latn via labels/latin_to_nko.py)
  4. cipher     (Deterministic bijective substitution cipher of English, negative control)
"""
import argparse
import json
import string
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labels"))
import latin_to_nko as L2N


def load_flores_dev(flores_root: Path) -> dict[str, list[str]]:
    eng = [l.strip() for l in (flores_root / "dev" / "eng_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()]
    bam = [l.strip() for l in (flores_root / "dev" / "bam_Latn.dev").read_text(encoding="utf-8").splitlines() if l.strip()]
    nqo = [L2N.convert(s) for s in bam]
    alpha = string.ascii_lowercase
    perm = list(alpha)
    np.random.default_rng(1337).shuffle(perm)
    cmap = str.maketrans(alpha + alpha.upper(), "".join(perm) + "".join(c.upper() for c in perm))
    cip = [s.translate(cmap) for s in eng]
    return {"eng_Latn": eng, "bam_Latn": bam, "nqo_Nkoo": nqo, "cipher": cip}


def extract_condition(lm, tokenizer, sents: list[str], probe_layers: list[int], max_len: int = 192):
    probe_set = set(probe_layers)
    outs = {li: [] for li in probe_layers}
    tok_lens = []
    t0 = time.time()
    n = len(sents)
    for idx, s in enumerate(sents):
        ids = tokenizer.encode(s)[:max_len]
        if not ids:
            ids = [tokenizer.eos_token_id or 0]
        tok_lens.append(len(ids))
        x = mx.array([ids], dtype=mx.int32)
        h = lm.embed_tokens(x)
        cache = [None] * len(lm.layers)
        fa_mask = create_attention_mask(h, cache[lm.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[lm.ssm_idx])
        step_vecs = []
        for li, layer in enumerate(lm.layers, 1):
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=cache[li - 1])
            if li in probe_set:
                hh = lm.norm(h) if li == len(lm.layers) else h
                vec = mx.mean(hh[0], axis=0).astype(mx.float32)
                outs[li].append(vec)
                step_vecs.append(vec)
        mx.eval(*step_vecs)
        if (idx + 1) % 200 == 0 or (idx + 1) == n:
            print(f"    {idx + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)
    return {li: np.stack([np.array(v) for v in outs[li]], axis=0) for li in probe_layers}, np.array(tok_lens, dtype=np.float32)


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def effective_rank(x: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = s ** 2
    p = p / np.maximum(p.sum(), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(xc.T @ yc, "fro") ** 2
    den = np.linalg.norm(xc.T @ xc, "fro") * np.linalg.norm(yc.T @ yc, "fro")
    return float(num / np.maximum(den, 1e-12))


def retrieval_at_k(q: np.ndarray, k_mat: np.ndarray, ks=(1, 5)) -> dict[str, float]:
    sim = l2_norm(q) @ l2_norm(k_mat).T
    ranks = np.argsort(-sim, axis=1)
    gt = np.arange(len(q))[:, None]
    return {f"R@{k}": float((ranks[:, :k] == gt).any(axis=1).mean()) for k in ks}


def fit_procrustes(x_cal: np.ndarray, y_cal: np.ndarray):
    xm = x_cal.mean(axis=0, keepdims=True)
    ym = y_cal.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd((x_cal - xm).T @ (y_cal - ym), full_matrices=False)
    return u @ vt, xm, ym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-4bit")
    ap.add_argument("--flores-root", default="flores_cache/flores200_dataset")
    ap.add_argument("--out", default="brainscan_v3_qwen35_9b_flores200.json")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    texts = load_flores_dev(Path(args.flores_root))
    if args.limit > 0:
        texts = {k: v[: args.limit] for k, v in texts.items()}
    n_total = len(texts["eng_Latn"])
    print(f"[data] Loaded N={n_total} FLORES-200 dev parallel sentences", flush=True)
    for k, v in texts.items():
        print(f"  {k:9s}: {v[0][:75]}", flush=True)

    print(f"[model] Loading {args.model} on MLX ...", flush=True)
    model, tokenizer = mlx_lm.load(args.model)
    lm = model.language_model.model
    nl = len(lm.layers)
    probe_layers = sorted(set([nl // 4, nl // 2, (3 * nl) // 4, nl - 2, nl]))
    print(f"[model] {nl} layers; probing {probe_layers}", flush=True)

    hidden = {}
    mean_toks = {}
    for cond in ["eng_Latn", "bam_Latn", "nqo_Nkoo", "cipher"]:
        print(f"[extract] {cond} ...", flush=True)
        hidden[cond], tl = extract_condition(lm, tokenizer, texts[cond], probe_layers, max_len=args.max_len)
        mean_toks[cond] = float(tl.mean())

    eng_tok = mean_toks["eng_Latn"]
    print("\nTokenization Information Tax (mean tokens vs eng_Latn):", flush=True)
    for c, m in mean_toks.items():
        print(f"  {c:9s}: {m:6.2f} tokens ({m / eng_tok:.2f}x)", flush=True)

    perm_idx = np.random.default_rng(args.seed).permutation(n_total)
    n_test = min(args.n_test, n_total // 2)
    test_idx = perm_idx[-n_test:]
    pool_idx = perm_idx[:-n_test]
    cal_sizes = [c for c in [64, 256, 512] if c <= len(pool_idx)]
    max_cal = max(cal_sizes)

    results = {
        "model_id": args.model,
        "source": "flores200_dev+latin_to_nko_canon",
        "backend": "mlx_metal",
        "n_total": n_total,
        "n_test": n_test,
        "cal_sizes": cal_sizes,
        "mean_tokens": mean_toks,
        "token_tax": {k: v / eng_tok for k, v in mean_toks.items()},
        "layers": {},
    }

    print(
        f"\n{'Layer':>5} | {'Cond':>8} | {'erank':>6} | {'er_rat':>6} | {'CKA':>5} | "
        f"{'Raw R@1':>7} | {'Raw R@5':>7} | {'P' + str(max_cal) + ' R@1':>8} | {'P' + str(max_cal) + ' R@5':>8}",
        flush=True,
    )
    print("-" * 86, flush=True)
    for li in probe_layers:
        results["layers"][str(li)] = {}
        e_mat = hidden["eng_Latn"][li]
        er_eng = effective_rank(e_mat)
        results["layers"][str(li)]["eng_Latn"] = {"erank": er_eng}
        print(f"{li:5d} | {'eng_Latn':>8} | {er_eng:6.1f} | {1.00:6.2f} | {1.00:5.2f} | {1.000:7.3f} | {1.000:7.3f} | {1.000:8.3f} | {1.000:8.3f}", flush=True)
        for cond in ["bam_Latn", "nqo_Nkoo", "cipher"]:
            x_mat = hidden[cond][li]
            er = effective_rank(x_mat)
            cka = linear_cka(x_mat[test_idx], e_mat[test_idx])
            raw = retrieval_at_k(x_mat[test_idx], e_mat[test_idx])
            proc = {}
            for nc in cal_sizes:
                ci = pool_idx[:nc]
                r_mat, xm, ym = fit_procrustes(x_mat[ci], e_mat[ci])
                proc[str(nc)] = retrieval_at_k((x_mat[test_idx] - xm) @ r_mat, e_mat[test_idx] - ym)
            results["layers"][str(li)][cond] = {
                "erank": er,
                "erank_ratio_vs_eng": er / max(er_eng, 1e-8),
                "cka": cka,
                "raw": raw,
                "procrustes": proc,
            }
            pm = proc[str(max_cal)]
            print(
                f"{li:5d} | {cond:>8} | {er:6.1f} | {er / max(er_eng, 1e-8):6.2f} | {cka:5.2f} | "
                f"{raw['R@1']:7.3f} | {raw['R@5']:7.3f} | {pm['R@1']:8.3f} | {pm['R@5']:8.3f}",
                flush=True,
            )

    best_li = max(
        [str(li) for li in probe_layers],
        key=lambda l: results["layers"][l]["nqo_Nkoo"]["procrustes"][str(max_cal)]["R@1"],
    )
    nb = results["layers"][best_li]["nqo_Nkoo"]
    cb = results["layers"][best_li]["cipher"]
    bb = results["layers"][best_li]["bam_Latn"]
    rr = nb["raw"]["R@1"]
    pr1 = nb["procrustes"][str(max_cal)]["R@1"]
    cr1 = cb["procrustes"][str(max_cal)]["R@1"]
    er_rat = nb["erank_ratio_vs_eng"]
    if (pr1 - rr >= 0.20) and (cr1 < 0.05):
        verdict = "ORTHOGONAL_ROTATION_RECOVERABLE"
    elif (pr1 < 0.10) and (er_rat < 0.50):
        verdict = "DIMENSIONAL_COLLAPSE_CONFIRMED"
    else:
        verdict = "PARTIAL_OR_LOW_ALIGNMENT_MOVE_TO_SCRIPT_JEPA"

    results["gate_p1"] = {
        "best_layer": int(best_li),
        "max_cal": max_cal,
        "nko_raw_r1": rr,
        "nko_procrustes_r1": pr1,
        "nko_procrustes_r5": nb["procrustes"][str(max_cal)]["R@5"],
        "bam_raw_r1": bb["raw"]["R@1"],
        "bam_procrustes_r1": bb["procrustes"][str(max_cal)]["R@1"],
        "bam_procrustes_r5": bb["procrustes"][str(max_cal)]["R@5"],
        "cipher_raw_r1": cb["raw"]["R@1"],
        "cipher_procrustes_r1": cr1,
        "cipher_procrustes_r5": cb["procrustes"][str(max_cal)]["R@5"],
        "nko_erank_ratio": er_rat,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== NIP-0016 GATE P1 VERDICT ===", flush=True)
    print(json.dumps(results["gate_p1"], indent=2), flush=True)
    print(f"[done] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
