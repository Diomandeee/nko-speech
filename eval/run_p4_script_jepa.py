#!/usr/bin/env python3
"""NIP-0016 Gate P4 (v2 Production): Atomic TBU-BPE Multilingual Script-JEPA + N-Scaled SIGReg.

Fixes all v1 audit findings:
  1. Uses labels/nko_atomic_bpe.py (embedded NFC, 160 PUA-atomic TBU/dotted-consonant clusters,
     isolated N'Ko/Latin punctuation, 0 floating tone marks, 0 illegal tone+consonant merges).
  2. Dual-granularity Balestriero-LeCun LeJEPA architecture:
       - Momentum EMA target encoder (m = 0.996) over unmasked inputs.
       - Masked-token latent predictor (predicts EMA token latents at masked positions, d=256).
       - Cross-script utterance predictor + temperature-floored symmetric InfoNCE (tau >= 0.05).
  3. True sample-size-scaled Epps-Pulley SIGReg (N * CF_error, M=1024) on both utterance and
     token embeddings so absolute effective rank stays wide (no low-rank pinching).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "labels"))
from nko_atomic_bpe import audit_tokenizer, train_nko_atomic_bpe  # noqa: E402


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def epps_pulley_sigreg(z: torch.Tensor, n_proj: int = 1024, t_max: float = 3.0, n_t: int = 17) -> torch.Tensor:
    """Isotropic Gaussian regularizer: exact 2nd-order covariance isotropy + Epps-Pulley CF Gaussianity.

    1. Variance hinge + off-diagonal covariance penalty forces Cov(Z) -> I_d (full effective rank, zero collapse).
    2. Sample-scaled Epps-Pulley characteristic-function test (arXiv:2610.39302) forces higher-order 1D
       marginals along M=1024 random unit directions to match N(0, 1).
    """
    z = z.float()
    n, d = z.shape
    if n < 4:
        return z.new_tensor(0.0)
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()

    # Standardize coordinates first so off-diagonal correlation penalty is scale-invariant (O(d) under rank collapse!)
    zn = zc / std.unsqueeze(0)
    corr = (zn.T @ zn) / max(n - 1, 1)
    off_diag = (corr - torch.diag(torch.diag(corr))).pow(2).sum() / d

    a = F.normalize(torch.randn(d, n_proj, device=z.device, dtype=torch.float32), dim=0)
    proj = zn @ a  # (N, M)
    t = torch.linspace(-t_max, t_max, n_t, device=z.device, dtype=torch.float32)
    tx = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ec_re, ec_im = torch.cos(tx).mean(0), torch.sin(tx).mean(0)
    tgt = torch.exp(-0.5 * (t ** 2)).view(1, -1)
    cf_loss = float(n) * (((ec_re - tgt) ** 2 + ec_im ** 2) * tgt).mean()
    return 10.0 * var_loss + 1.0 * off_diag + 0.1 * cf_loss


def effective_rank(x: np.ndarray) -> float:
    xc = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = s ** 2
    p = p / np.maximum(p.sum(), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def retrieval_at_k(q: np.ndarray, k_mat: np.ndarray, ks=(1, 5, 10)) -> dict:
    sim = l2_norm(q) @ l2_norm(k_mat).T
    ranks = np.argsort(-sim, axis=1)
    gt = np.arange(len(q))[:, None]
    return {f"R@{k}": float((ranks[:, :k] == gt).any(axis=1).mean()) for k in ks}


def fit_procrustes(x_cal: np.ndarray, y_cal: np.ndarray):
    xm, ym = x_cal.mean(0, keepdims=True), y_cal.mean(0, keepdims=True)
    u, _, vt = np.linalg.svd((x_cal - xm).T @ (y_cal - ym), full_matrices=False)
    return u @ vt, xm, ym


class ParallelLeJEPADataset(Dataset):
    """Returns both clean and masked token sequences for EMA target + student predictor."""

    def __init__(self, encoded_pairs, max_len: int = 64, mask_prob: float = 0.20):
        self.pairs = encoded_pairs
        self.max_len = max_len
        self.mask_prob = mask_prob

    def _prep(self, ids: list[int]):
        clean = [2] + ids[: self.max_len - 1]
        masked = list(clean)
        mpos = [False] * len(clean)
        for i in range(1, len(clean)):
            if random.random() < self.mask_prob:
                masked[i] = 3
                mpos[i] = True
        if len(clean) > 1 and not any(mpos):
            j = random.randrange(1, len(clean))
            masked[j] = 3
            mpos[j] = True
        return clean, masked, mpos

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        n_ids, t_ids = self.pairs[idx]
        return (*self._prep(n_ids), *self._prep(t_ids))


def collate_lejepa(batch, max_len: int = 64):
    def pad_group(cleans, maskeds, mposs):
        ml = min(max_len, max(len(s) for s in cleans))
        c_out = torch.zeros((len(cleans), ml), dtype=torch.long)
        m_out = torch.zeros((len(cleans), ml), dtype=torch.long)
        pad_m = torch.ones((len(cleans), ml), dtype=torch.bool)
        msk_m = torch.zeros((len(cleans), ml), dtype=torch.bool)
        for i, (c, m, mp) in enumerate(zip(cleans, maskeds, mposs)):
            L = min(len(c), ml)
            c_out[i, :L] = torch.tensor(c[:L], dtype=torch.long)
            m_out[i, :L] = torch.tensor(m[:L], dtype=torch.long)
            pad_m[i, :L] = False
            msk_m[i, :L] = torch.tensor(mp[:L], dtype=torch.bool)
        return c_out, m_out, pad_m, msk_m

    nc, nm, npad, nmsk = pad_group([b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch])
    tc, tm, tpad, tmsk = pad_group([b[3] for b in batch], [b[4] for b in batch], [b[5] for b in batch])
    return nc, nm, npad, nmsk, tc, tm, tpad, tmsk


class DualGranularityScriptJEPA(nn.Module):
    """Produces both 256-D token/TBU embeddings and 256-D utterance embeddings."""

    def __init__(self, vocab_size: int, d_model: int = 384, n_heads: int = 6, n_layers: int = 6, d_out: int = 256, max_len: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        enc_l = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_l, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj_tok = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_out))
        self.proj_utt = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_out))

    def forward_dual(self, ids: torch.Tensor, key_padding_mask: torch.Tensor):
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.norm(self.tr(self.emb(ids) + self.pos(pos), src_key_padding_mask=key_padding_mask))
        z_tok = self.proj_tok(h)  # (B, L, d_out)
        valid = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        z_utt = self.proj_utt(pooled)  # (B, d_out)
        return z_utt, z_tok

    def forward(self, ids: torch.Tensor, key_padding_mask: torch.Tensor):
        return self.forward_dual(ids, key_padding_mask)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=".")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--lambda-sig", type=float, default=1.0, help="Weight on Cov+Epps-Pulley SIGReg isotropy")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    nico_dir = work / "nicolingua"

    device = pick_device()
    print(f"[env] device={device}", flush=True)

    if not (nico_dir / "data").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/mdoumbouya/nicolingua-0005-nqo-nmt-resources.git", str(nico_dir)],
            check=True,
        )
        subprocess.run(["git", "-C", str(nico_dir), "fetch", "--depth", "1", "origin", "247e36773e923a7e2bf82be95afd4e77a56d4db7"], check=True)
        subprocess.run(["git", "-C", str(nico_dir), "checkout", "247e36773e923a7e2bf82be95afd4e77a56d4db7"], check=True)

    data_dir = nico_dir / "data"
    pairs_en, pairs_fr = [], []
    for nqo_f in sorted(data_dir.glob("*parallel*.nqo_Nkoo")):
        stem = nqo_f.name[: -len(".nqo_Nkoo")]
        nqo_lines = nqo_f.read_text(encoding="utf-8").splitlines()
        for ext, bucket in ((".eng_Latn", pairs_en), ((".fra_Latn"), pairs_fr)):
            tf = data_dir / f"{stem}{ext}"
            if tf.exists():
                for n, t in zip(nqo_lines, tf.read_text(encoding="utf-8").splitlines()):
                    n, t = unicodedata.normalize("NFC", n.strip()), unicodedata.normalize("NFC", t.strip())
                    if len(n) >= 6 and len(t) >= 6:
                        bucket.append((n, t, stem))

    baba2_en = [(n, e) for (n, e, s) in pairs_en if s == "baba_mamadi_diane_parallel_002" and len(e) >= 25 and len(e.split()) >= 5]
    rng = random.Random(args.seed)
    rng.shuffle(baba2_en)
    seen_eval, eval_pool = set(), []
    for n, e in baba2_en:
        if e.lower() not in seen_eval:
            seen_eval.add(e.lower())
            eval_pool.append((n, e))
        if len(eval_pool) >= 912:
            break
    eval_nqo_set = {n for n, _ in eval_pool}
    eval_en_set = {e.lower() for _, e in eval_pool}
    cal_pairs, test_pairs = eval_pool[:512], eval_pool[512:912]
    train_pairs = [(n, t) for (n, t, _) in pairs_en if n not in eval_nqo_set and t.lower() not in eval_en_set] + [
        (n, t) for (n, t, _) in pairs_fr if n not in eval_nqo_set
    ]
    print(f"[split] train={len(train_pairs):,} | cal={len(cal_pairs)} | test={len(test_pairs)}", flush=True)

    tok_path = work / f"nko_atomic_bpe_{args.vocab_size}.json"
    print(f"[tok] Training Atomic TBU-BPE-{args.vocab_size} strictly on train split...", flush=True)
    uniq_nqo = list({n for n, _ in train_pairs})
    lat_all = [t for _, t in train_pairs]
    tok = train_nko_atomic_bpe(uniq_nqo, lat_all, vocab_size=args.vocab_size, nqo_upsample=2, save_path=tok_path)
    tok_audit = audit_tokenizer(tok)
    print(f"[tok-audit] {json.dumps(tok_audit, ensure_ascii=False)}", flush=True)
    assert tok_audit["phonologically_legal"], f"Tokenizer failed phonological audit: {tok_audit}"

    nqo_lens = [len(tok.encode(n).ids) for n, _ in test_pairs]
    eng_lens = [len(tok.encode(e).ids) for _, e in test_pairs]
    tok_tax = float(np.mean(nqo_lens) / max(np.mean(eng_lens), 1e-8))
    print(f"[tok] Held-out mean tokens: nqo_toned={np.mean(nqo_lens):.2f}, eng_Latn={np.mean(eng_lens):.2f} (tax={tok_tax:.2f}x)", flush=True)

    n_encs = tok.encode_batch([n for n, _ in train_pairs])
    t_encs = tok.encode_batch([t for _, t in train_pairs])
    encoded_train = [(a.ids, b.ids) for a, b in zip(n_encs, t_encs)]

    n_heads = 8 if args.d_model % 8 == 0 else 6
    enc = DualGranularityScriptJEPA(args.vocab_size, d_model=args.d_model, n_heads=n_heads, n_layers=args.n_layers, d_out=256).to(device)
    ema_enc = copy.deepcopy(enc).eval()
    for p in ema_enc.parameters():
        p.requires_grad = False

    utt_pred = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)
    tok_pred = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)
    log_tau = nn.Parameter(torch.tensor(math.log(14.0), device=device))

    @torch.no_grad()
    def eval_p4():
        enc.eval()
        def embed_list(texts):
            vecs = []
            for i in range(0, len(texts), 128):
                encs = tok.encode_batch(texts[i : i + 128])
                seqs = [[2] + e.ids[: args.max_len - 1] for e in encs]
                ml = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), ml), 0, dtype=torch.long, device=device)
                pm = torch.ones((len(seqs), ml), dtype=torch.bool, device=device)
                for j, s in enumerate(seqs):
                    ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    pm[j, : len(s)] = False
                vecs.append(enc(ids, pm).float().cpu().numpy())
            return np.concatenate(vecs, axis=0)
        zn_c, ze_c = embed_list([n for n, _ in cal_pairs]), embed_list([e for _, e in cal_pairs])
        zn_t, ze_t = embed_list([n for n, _ in test_pairs]), embed_list([e for _, e in test_pairs])
        raw = retrieval_at_k(zn_t, ze_t)
        r_mat, xm, ym = fit_procrustes(zn_c, ze_c)
        proc = retrieval_at_k((zn_t - xm) @ r_mat, ze_t - ym)
        er_n, er_e = effective_rank(zn_t), effective_rank(ze_t)
        enc.train()
        return {
            "raw": raw,
            "procrustes": proc,
            "erank_nqo": round(er_n, 2),
            "erank_eng": round(er_e, 2),
            "erank_ratio": round(er_n / max(er_e, 1e-8), 4),
        }

    loader = DataLoader(
        ParallelLeJEPADataset(encoded_train, max_len=args.max_len),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=lambda b: collate_lejepa(b, args.max_len), drop_last=True,
    )
    params = list(enc.parameters()) + list(utt_pred.parameters()) + list(tok_pred.parameters()) + [log_tau]
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=args.steps, pct_start=0.08)
    ema_m = 0.996

    t0, step = time.time(), 0
    enc.train(); utt_pred.train(); tok_pred.train()
    while step < args.steps:
        for nc, nm, npad, nmsk, tc, tm, tpad, tmsk in loader:
            step += 1
            nc, nm, npad, nmsk = nc.to(device), nm.to(device), npad.to(device), nmsk.to(device)
            tc, tm, tpad, tmsk = tc.to(device), tm.to(device), tpad.to(device), tmsk.to(device)
            opt.zero_grad(set_to_none=True)

            zn, hn = enc.forward_dual(nm, npad)
            zt, ht = enc.forward_dual(tm, tpad)
            with torch.no_grad():
                zn_tgt, hn_tgt = ema_enc.forward_dual(nc, npad)
                zt_tgt, ht_tgt = ema_enc.forward_dual(tc, tpad)

            # 1. Masked-token latent JEPA prediction against EMA target
            l_tok_n = F.mse_loss(tok_pred(hn[nmsk]), hn_tgt[nmsk]) if nmsk.any() else zn.new_tensor(0.0)
            l_tok_t = F.mse_loss(tok_pred(ht[tmsk]), ht_tgt[tmsk]) if tmsk.any() else zn.new_tensor(0.0)
            loss_tok_jepa = 0.5 * (l_tok_n + l_tok_t)

            # 2. Cross-script utterance JEPA prediction against EMA target
            loss_utt_jepa = 0.5 * (F.mse_loss(utt_pred(zn), zt_tgt) + F.mse_loss(utt_pred(zt), zn_tgt))

            # 3. Temperature-floored symmetric InfoNCE (scale clamped to [5, 20] -> tau >= 0.05)
            scale = log_tau.exp().clamp(min=5.0, max=20.0)
            logits = (F.normalize(zn.float(), dim=-1) @ F.normalize(zt.float(), dim=-1).T) * scale
            labels = torch.arange(len(zn), device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # 4. N-scaled Epps-Pulley SIGReg on both utterance and sampled non-pad token latents
            valid_hn = hn[~npad]
            if len(valid_hn) > 256:
                valid_hn = valid_hn[torch.randperm(len(valid_hn), device=device)[:256]]
            loss_sig = 0.4 * epps_pulley_sigreg(zn) + 0.4 * epps_pulley_sigreg(zt) + 0.2 * epps_pulley_sigreg(valid_hn)

            loss = loss_nce + 0.5 * (loss_utt_jepa + loss_tok_jepa) + args.lambda_sig * loss_sig
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()

            with torch.no_grad():
                for p_s, p_e in zip(enc.parameters(), ema_enc.parameters()):
                    p_e.data.mul_(ema_m).add_(p_s.data, alpha=1.0 - ema_m)

            if device.type == "mps" and step % 50 == 0:
                torch.mps.empty_cache()

            if step % args.eval_every == 0 or step == 1 or step == args.steps:
                m = eval_p4()
                print(
                    f"step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | nce={loss_nce.item():.3f} tjepa={loss_tok_jepa.item():.3f} ep_sig={loss_sig.item():.2f} | "
                    f"Raw R@1={m['raw']['R@1']:.3f} R@5={m['raw']['R@5']:.3f} | "
                    f"Proc R@1={m['procrustes']['R@1']:.3f} R@5={m['procrustes']['R@5']:.3f} | "
                    f"erank={m['erank_nqo']:.1f}/{m['erank_eng']:.1f} ({m['erank_ratio']:.2f})",
                    flush=True,
                )
            if step >= args.steps:
                break

    p4_res = eval_p4()
    p4_res["tokenizer_audit"] = tok_audit
    p4_res["token_tax_vs_eng"] = round(tok_tax, 4)
    p4_res["mean_tokens_nqo"] = round(float(np.mean(nqo_lens)), 2)
    p4_res["mean_tokens_eng"] = round(float(np.mean(eng_lens)), 2)
    p4_res["gate_p4_pass"] = bool(
        tok_audit["phonologically_legal"]
        and p4_res["procrustes"]["R@5"] >= 0.60
        and p4_res["erank_ratio"] >= 0.75
        and p4_res["erank_nqo"] >= 32.0
    )
    p4_res["elapsed_s"] = round(time.time() - t0, 1)
    p4_res["device"] = str(device)
    p4_res["steps"] = args.steps
    p4_res["batch_size"] = args.batch_size
    (work / "gate_p4_v2_script_jepa_result.json").write_text(json.dumps(p4_res, indent=2, ensure_ascii=False))
    torch.save({"enc": enc.state_dict(), "ema_enc": ema_enc.state_dict(), "tok_path": str(tok_path), "p4_res": p4_res}, work / "script_jepa_p4_v2.pt")
    print("=== NIP-0016 GATE P4 (v2 PRODUCTION) RECEIPT ===", flush=True)
    print(json.dumps(p4_res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
