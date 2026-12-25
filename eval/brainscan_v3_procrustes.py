#!/usr/bin/env python3
"""NIP-0016 Gate P1: Brain Scanner v3 (Procrustes Rotatability vs. Dimensional Collapse).

Runs on parallel FLORES-200 (dev or devtest) across 4 matched conditions:
  1. eng_Latn  (English anchor)
  2. bam_Latn  (Latin Bambara)
  3. nqo_Nkoo  (Canonical toned N'Ko)
  4. cipher    (Deterministic bijective substitution cipher of English, negative control)

Measures per layer (middle-to-late):
  - Tokenization information tax (mean tokens vs eng_Latn)
  - Spectral effective rank erank(H)
  - Linear CKA against eng_Latn
  - Raw cosine Retrieval@1 and Retrieval@5 (cond -> eng_Latn)
  - Out-of-sample Orthogonal Procrustes R* in O(d) (closed-form SVD) for N_cal in {64, 256, 512}
  - Pre-registered NIP-0016 Gate P1 verdict
"""
import argparse
import json
import os
import string
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

FLORES_URL = "https://tinyurl.com/flores200dataset"
FLORES_LANGS = ("eng_Latn", "bam_Latn", "nqo_Nkoo")


def ensure_flores(cache_dir: Path, split: str) -> dict[str, list[str]]:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labels"))
    import latin_to_nko as L2N

    cache_dir.mkdir(parents=True, exist_ok=True)
    extract_root = cache_dir / "flores200_dataset"
    eng_path = extract_root / split / f"eng_Latn.{split}"
    bam_path = extract_root / split / f"bam_Latn.{split}"
    if not eng_path.exists() or not bam_path.exists():
        tgz = cache_dir / "flores200_dataset.tar.gz"
        if not tgz.exists():
            print(f"[data] Downloading FLORES-200 archive from {FLORES_URL} ...", flush=True)
            req = urllib.request.Request(FLORES_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tgz, "wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
        print(f"[data] Extracting eng_Latn & bam_Latn ({split}) ...", flush=True)
        wanted = {f"flores200_dataset/{split}/eng_Latn.{split}", f"flores200_dataset/{split}/bam_Latn.{split}"}
        with tarfile.open(tgz, "r:gz") as tf:
            members = []
            for m in tf.getmembers():
                norm = m.name.lstrip("./")
                if norm in wanted:
                    m.name = norm
                    members.append(m)
            if len(members) != len(wanted):
                raise RuntimeError(f"Expected {wanted}, found {[m.name for m in members]}")
            tf.extractall(path=cache_dir, members=members)
        tgz.unlink(missing_ok=True)

    eng = [line.strip() for line in eng_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bam = [line.strip() for line in bam_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    nqo = [L2N.convert(s) for s in bam]
    texts = {"eng_Latn": eng, "bam_Latn": bam, "nqo_Nkoo": nqo}

    n = len(texts["eng_Latn"])
    for lang, lines in texts.items():
        if len(lines) != n:
            raise RuntimeError(f"Misaligned FLORES counts: eng_Latn={n}, {lang}={len(lines)}")

    alpha = string.ascii_lowercase
    perm = list(alpha)
    np.random.default_rng(1337).shuffle(perm)
    cmap = str.maketrans(alpha + alpha.upper(), "".join(perm) + "".join(c.upper() for c in perm))
    texts["cipher"] = [s.translate(cmap) for s in texts["eng_Latn"]]
    return texts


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
    qn, kn = l2_norm(q), l2_norm(k_mat)
    sim = qn @ kn.T
    ranks = np.argsort(-sim, axis=1)
    gt = np.arange(len(q))[:, None]
    return {f"R@{k}": float((ranks[:, :k] == gt).any(axis=1).mean()) for k in ks}


def fit_procrustes(x_cal: np.ndarray, y_cal: np.ndarray):
    xm = x_cal.mean(axis=0, keepdims=True)
    ym = y_cal.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd((x_cal - xm).T @ (y_cal - ym), full_matrices=False)
    return u @ vt, xm, ym


@torch.no_grad()
def extract_embeddings(
    model,
    tokenizer,
    sentences: list[str],
    layer_idxs: list[int],
    device: str,
    batch_size: int,
    max_len: int,
):
    tok_lens = []
    outs = {li: [] for li in layer_idxs}
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        tok_lens.extend(enc["attention_mask"].sum(dim=1).tolist())
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        mask = enc["attention_mask"].unsqueeze(-1).to(out.hidden_states[0].dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        for li in layer_idxs:
            hs = out.hidden_states[li]
            pooled = (hs * mask).sum(dim=1) / denom
            outs[li].append(pooled.float().cpu().numpy())
    return {li: np.concatenate(v, axis=0) for li, v in outs.items()}, np.array(tok_lens, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--split", choices=["dev", "devtest"], default="dev")
    ap.add_argument("--cache-dir", default="flores_cache")
    ap.add_argument("--out", default="brainscan_v3_results.json")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--cal-sizes", default="64,256,512")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    cal_sizes = [int(x) for x in args.cal_sizes.split(",")]
    texts = ensure_flores(Path(args.cache_dir), args.split)
    n_total = len(texts["eng_Latn"])
    print(f"[data] Loaded N={n_total} parallel sentences ({args.split})", flush=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    print(f"[model] Loading {args.model} on {device} ({dtype}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    nl = model.config.num_hidden_layers
    layer_idxs = sorted(set([nl // 4, nl // 2, (3 * nl) // 4, nl - 2, nl]))
    print(f"[model] {nl} layers; probing {layer_idxs}", flush=True)

    hidden = {}
    mean_toks = {}
    for cond in ["eng_Latn", "bam_Latn", "nqo_Nkoo", "cipher"]:
        print(f"[extract] {cond} ...", flush=True)
        hidden[cond], tl = extract_embeddings(
            model, tokenizer, texts[cond], layer_idxs, device, args.batch_size, args.max_len
        )
        mean_toks[cond] = float(tl.mean())

    eng_tok = mean_toks["eng_Latn"]
    print("\nTokenization Information Tax (vs eng_Latn):", flush=True)
    for c, m in mean_toks.items():
        print(f"  {c:9s}: {m:6.2f} tokens ({m / eng_tok:.2f}x)", flush=True)

    perm_idx = np.random.default_rng(args.seed).permutation(n_total)
    test_idx = perm_idx[-args.n_test :]
    pool_idx = perm_idx[: -args.n_test]
    max_cal = max(cal_sizes)
    if len(pool_idx) < max_cal:
        raise ValueError(f"Pool size {len(pool_idx)} < max cal size {max_cal}")

    results = {
        "model_id": args.model,
        "split": args.split,
        "device": device,
        "n_total": n_total,
        "n_test": args.n_test,
        "cal_sizes": cal_sizes,
        "mean_tokens": mean_toks,
        "token_tax": {k: v / eng_tok for k, v in mean_toks.items()},
        "layers": {},
    }

    print(
        f"\n{'Layer':>5} | {'Cond':>8} | {'erank':>6} | {'er_rat':>6} | {'CKA':>5} | "
        f"{'Raw R@1':>7} | {'Raw R@5':>7} | {'P512 R@1':>8} | {'P512 R@5':>8}",
        flush=True,
    )
    print("-" * 86, flush=True)
    for li in layer_idxs:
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
                x_rot = (x_mat[test_idx] - xm) @ r_mat
                e_cen = e_mat[test_idx] - ym
                proc[str(nc)] = retrieval_at_k(x_rot, e_cen)
            results["layers"][str(li)][cond] = {
                "erank": er,
                "erank_ratio_vs_eng": er / max(er_eng, 1e-8),
                "cka": cka,
                "raw": raw,
                "procrustes": proc,
            }
            p_max = proc[str(max_cal)]
            print(
                f"{li:5d} | {cond:>8} | {er:6.1f} | {er / max(er_eng, 1e-8):6.2f} | {cka:5.2f} | "
                f"{raw['R@1']:7.3f} | {raw['R@5']:7.3f} | {p_max['R@1']:8.3f} | {p_max['R@5']:8.3f}",
                flush=True,
            )

    best_li = max(
        [str(li) for li in layer_idxs],
        key=lambda l: results["layers"][l]["nqo_Nkoo"]["procrustes"][str(max_cal)]["R@1"],
    )
    nko_b = results["layers"][best_li]["nqo_Nkoo"]
    cip_b = results["layers"][best_li]["cipher"]
    bam_b = results["layers"][best_li]["bam_Latn"]
    raw_r1 = nko_b["raw"]["R@1"]
    rot_r1 = nko_b["procrustes"][str(max_cal)]["R@1"]
    cip_r1 = cip_b["procrustes"][str(max_cal)]["R@1"]
    er_ratio = nko_b["erank_ratio_vs_eng"]

    if (rot_r1 - raw_r1 >= 0.20) and (cip_r1 < 0.05):
        verdict = "ORTHOGONAL_ROTATION_RECOVERABLE"
    elif (rot_r1 < 0.10) and (er_ratio < 0.50):
        verdict = "DIMENSIONAL_COLLAPSE_CONFIRMED"
    else:
        verdict = "PARTIAL_OR_LOW_ALIGNMENT_MOVE_TO_SCRIPT_JEPA"

    results["gate_p1"] = {
        "best_layer": int(best_li),
        "nko_raw_r1": raw_r1,
        "nko_procrustes_max_r1": rot_r1,
        "nko_procrustes_max_r5": nko_b["procrustes"][str(max_cal)]["R@5"],
        "bam_raw_r1": bam_b["raw"]["R@1"],
        "bam_procrustes_max_r1": bam_b["procrustes"][str(max_cal)]["R@1"],
        "cipher_procrustes_max_r1": cip_r1,
        "nko_erank_ratio": er_ratio,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== NIP-0016 GATE P1 VERDICT ===", flush=True)
    print(json.dumps(results["gate_p1"], indent=2), flush=True)
    print(f"[done] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
