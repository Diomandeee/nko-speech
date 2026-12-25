#!/usr/bin/env python3
"""NIP-0016 Gate P1b: Reviewer-proof human-written toned N'Ko + PCA-k Procrustes on MLX.

Closes the two methodological critiques of P1 (FLORES-200 Latin->N'Ko + full d=4096 Procrustes):
  1. Uses human-written, fully toned parallel N'Ko from nicolingua-0005-nqo (Baba Mamadi Diane),
     paired with human English (eng_Latn), human French (fra_Latn, positive control),
     tone-stripped human N'Ko (nqo_untoned), and a bijective English cipher (negative control).
  2. Evaluates both full-d Procrustes and overdetermined PCA-k truncated Procrustes
     for k in {32, 64, 128, 256}, fit strictly on the calibration split with zero leakage.
"""
import argparse
import json
import string
import time
import unicodedata
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
import numpy as np


# N'Ko combining tone / length marks (U+07EB..U+07F3)
NKO_TONE_MARKS = set(range(0x07EB, 0x07F4))


def has_nko_tone_mark(s: str) -> bool:
    return any(ord(ch) in NKO_TONE_MARKS for ch in unicodedata.normalize("NFC", s))


def strip_nko_tone_marks(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFC", s) if ord(ch) not in NKO_TONE_MARKS)


def load_nicolingua_parallel(nico_dir: Path, prefix: str, n_sample: int, seed: int) -> dict[str, list[str]]:
    eng_lines = (nico_dir / f"{prefix}.eng_Latn").read_text(encoding="utf-8").splitlines()
    fra_lines = (nico_dir / f"{prefix}.fra_Latn").read_text(encoding="utf-8").splitlines()
    nqo_lines = (nico_dir / f"{prefix}.nqo_Nkoo").read_text(encoding="utf-8").splitlines()
    assert len(eng_lines) == len(fra_lines) == len(nqo_lines), (
        f"Line count mismatch: eng={len(eng_lines)} fra={len(fra_lines)} nqo={len(nqo_lines)}"
    )

    # Filter to natural multi-word sentences with N'Ko tone marks and deduplicate by English text
    seen = set()
    kept = []
    for e, f, n in zip(eng_lines, fra_lines, nqo_lines):
        e, f, n = e.strip(), f.strip(), n.strip()
        if len(e) < 25 or len(e) > 260 or len(e.split()) < 5:
            continue
        if len(f) < 20 or len(n) < 15:
            continue
        if not has_nko_tone_mark(n):
            continue
        key = e.lower()
        if key in seen:
            continue
        seen.add(key)
        kept.append((e, f, n))

    rng = np.random.default_rng(seed)
    if len(kept) > n_sample:
        idx = rng.choice(len(kept), size=n_sample, replace=False)
        kept = [kept[i] for i in idx]

    eng = [x[0] for x in kept]
    fra = [x[1] for x in kept]
    nqo_toned = [x[2] for x in kept]
    nqo_untoned = [strip_nko_tone_marks(x[2]) for x in kept]

    alpha = string.ascii_lowercase
    perm = list(alpha)
    np.random.default_rng(1337).shuffle(perm)
    cmap = str.maketrans(alpha + alpha.upper(), "".join(perm) + "".join(c.upper() for c in perm))
    cip = [s.translate(cmap) for s in eng]

    return {
        "eng_Latn": eng,
        "fra_Latn": fra,
        "nqo_toned": nqo_toned,
        "nqo_untoned": nqo_untoned,
        "cipher": cip,
    }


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
        if (idx + 1) % 150 == 0 or (idx + 1) == n:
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


def eval_pca_procrustes(x_cal: np.ndarray, y_cal: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, ks=(32, 64, 128, 256)):
    xm = x_cal.mean(axis=0, keepdims=True)
    ym = y_cal.mean(axis=0, keepdims=True)
    xc = x_cal - xm
    yc = y_cal - ym
    xt = x_test - xm
    yt = y_test - ym
    _, _, vtx = np.linalg.svd(xc, full_matrices=False)
    _, _, vty = np.linalg.svd(yc, full_matrices=False)
    out = {}
    max_k = min(vtx.shape[0], vty.shape[0])
    for k in ks:
        if k > max_k:
            continue
        ux = vtx[:k].T  # (d, k)
        uy = vty[:k].T  # (d, k)
        xc_k = xc @ ux
        yc_k = yc @ uy
        u, _, vt = np.linalg.svd(xc_k.T @ yc_k, full_matrices=False)
        rk = u @ vt
        out[str(k)] = retrieval_at_k((xt @ ux) @ rk, yt @ uy)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.5-9B-4bit")
    ap.add_argument("--nico-dir", default="nicolingua")
    ap.add_argument("--prefix", default="baba_mamadi_diane_parallel_002")
    ap.add_argument("--out", default="brainscan_v3_p1b_qwen35_9b_nicolingua.json")
    ap.add_argument("--n-sample", type=int, default=700)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    texts = load_nicolingua_parallel(Path(args.nico_dir), args.prefix, args.n_sample, args.seed)
    n_total = len(texts["eng_Latn"])
    print(f"[data] Loaded N={n_total} human-written toned parallel sentences from {args.prefix}", flush=True)
    for k, v in texts.items():
        print(f"  {k:11s}: {v[0][:75]}", flush=True)

    print(f"[model] Loading {args.model} on MLX ...", flush=True)
    model, tokenizer = mlx_lm.load(args.model)
    lm = model.language_model.model
    nl = len(lm.layers)
    probe_layers = sorted(set([nl // 4, nl // 2, (3 * nl) // 4, nl - 2, nl]))
    print(f"[model] {nl} layers; probing {probe_layers}", flush=True)

    conds = ["eng_Latn", "fra_Latn", "nqo_toned", "nqo_untoned", "cipher"]
    hidden = {}
    mean_toks = {}
    for cond in conds:
        print(f"[extract] {cond} ...", flush=True)
        hidden[cond], tl = extract_condition(lm, tokenizer, texts[cond], probe_layers, max_len=args.max_len)
        mean_toks[cond] = float(tl.mean())

    eng_tok = mean_toks["eng_Latn"]
    print("\nTokenization Information Tax (mean tokens vs eng_Latn):", flush=True)
    for c, m in mean_toks.items():
        print(f"  {c:11s}: {m:6.2f} tokens ({m / eng_tok:.2f}x)", flush=True)

    perm_idx = np.random.default_rng(args.seed).permutation(n_total)
    n_test = min(args.n_test, n_total // 2)
    test_idx = perm_idx[-n_test:]
    cal_idx = perm_idx[:-n_test]
    n_cal = len(cal_idx)

    results = {
        "model_id": args.model,
        "source": f"nicolingua-0005-nqo/{args.prefix}",
        "backend": "mlx_metal",
        "n_total": n_total,
        "n_cal": n_cal,
        "n_test": n_test,
        "mean_tokens": mean_toks,
        "token_tax": {k: v / eng_tok for k, v in mean_toks.items()},
        "layers": {},
    }

    print(
        f"\n{'L':>3} | {'Cond':>11} | {'erank':>5} | {'CKA':>4} | {'Raw1':>5} | "
        f"{'Full1':>5} | {'P32':>5} | {'P64':>5} | {'P128':>5} | {'P256':>5}",
        flush=True,
    )
    print("-" * 78, flush=True)
    for li in probe_layers:
        results["layers"][str(li)] = {}
        e_mat = hidden["eng_Latn"][li]
        er_eng = effective_rank(e_mat)
        results["layers"][str(li)]["eng_Latn"] = {"erank": er_eng}
        for cond in ["fra_Latn", "nqo_toned", "nqo_untoned", "cipher"]:
            x_mat = hidden[cond][li]
            er = effective_rank(x_mat)
            cka = linear_cka(x_mat[test_idx], e_mat[test_idx])
            raw = retrieval_at_k(x_mat[test_idx], e_mat[test_idx])
            r_mat, xm, ym = fit_procrustes(x_mat[cal_idx], e_mat[cal_idx])
            full_p = retrieval_at_k((x_mat[test_idx] - xm) @ r_mat, e_mat[test_idx] - ym)
            pca_p = eval_pca_procrustes(x_mat[cal_idx], e_mat[cal_idx], x_mat[test_idx], e_mat[test_idx])
            results["layers"][str(li)][cond] = {
                "erank": er,
                "erank_ratio_vs_eng": er / max(er_eng, 1e-8),
                "cka": cka,
                "raw": raw,
                "procrustes_full": full_p,
                "procrustes_pca": pca_p,
            }
            print(
                f"{li:3d} | {cond:>11} | {er:5.1f} | {cka:4.2f} | {raw['R@1']:5.3f} | "
                f"{full_p['R@1']:5.3f} | {pca_p['32']['R@1']:5.3f} | {pca_p['64']['R@1']:5.3f} | "
                f"{pca_p['128']['R@1']:5.3f} | {pca_p['256']['R@1']:5.3f}",
                flush=True,
            )

    best_li = max(
        [str(li) for li in probe_layers],
        key=lambda l: max(
            results["layers"][l]["nqo_toned"]["procrustes_full"]["R@1"],
            max(v["R@1"] for v in results["layers"][l]["nqo_toned"]["procrustes_pca"].values()),
        ),
    )
    nb = results["layers"][best_li]["nqo_toned"]
    ub = results["layers"][best_li]["nqo_untoned"]
    fb = results["layers"][best_li]["fra_Latn"]
    cb = results["layers"][best_li]["cipher"]
    best_pca_k = max(nb["procrustes_pca"], key=lambda k: nb["procrustes_pca"][k]["R@1"])
    results["gate_p1b"] = {
        "best_layer": int(best_li),
        "best_pca_k": int(best_pca_k),
        "nqo_toned_raw_r1": nb["raw"]["R@1"],
        "nqo_toned_full_r1": nb["procrustes_full"]["R@1"],
        "nqo_toned_best_pca_r1": nb["procrustes_pca"][best_pca_k]["R@1"],
        "nqo_toned_best_pca_r5": nb["procrustes_pca"][best_pca_k]["R@5"],
        "nqo_untoned_best_pca_r1": ub["procrustes_pca"][best_pca_k]["R@1"],
        "fra_best_pca_r1": fb["procrustes_pca"][best_pca_k]["R@1"],
        "cipher_best_pca_r1": cb["procrustes_pca"][best_pca_k]["R@1"],
        "nqo_toned_erank_ratio": nb["erank_ratio_vs_eng"],
        "elapsed_s": round(time.time() - t0, 1),
    }

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== NIP-0016 GATE P1b SUMMARY ===", flush=True)
    print(json.dumps(results["gate_p1b"], indent=2), flush=True)
    print(f"[done] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
