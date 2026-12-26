#!/usr/bin/env python3
"""NIP-0016 Gate P4: Good-View Multilingual Script-JEPA (Balanced BPE + SIGReg).

Replaces Qwen's 5.39x-6.64x N'Ko byte-level tokenization tax with a script-balanced
8,192-token BPE vocabulary (trained strictly on the train split of nicolingua-0005-nqo,
preserving all N'Ko combining tone marks), achieving ~1.0x tokenization parity with English.
Trains an isotropic (Epps-Pulley SIGReg, M=1024, d=256) Transformer JEPA encoder over
aligned {nqo_toned, eng_Latn, fra_Latn} pairs, holding out 912 unique natural sentences
(512 cal + 400 test) from baba_mamadi_diane_parallel_002.
"""
import argparse
import json
import math
import random
import subprocess
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sigreg_loss(z: torch.Tensor, n_proj: int = 1024, t_max: float = 3.0, n_t: int = 17) -> torch.Tensor:
    z = z.float()
    if z.shape[0] < 4:
        return z.new_tensor(0.0)
    A = F.normalize(torch.randn(z.shape[1], n_proj, device=z.device, dtype=torch.float32), dim=0)
    proj = z @ A
    t = torch.linspace(-t_max, t_max, n_t, device=z.device, dtype=torch.float32)
    tx = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ec_re, ec_im = torch.cos(tx).mean(0), torch.sin(tx).mean(0)
    tgt = torch.exp(-0.5 * (t ** 2)).view(1, -1)
    return (((ec_re - tgt) ** 2 + ec_im ** 2) * tgt).mean()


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


def train_balanced_bpe(train_pairs, vocab_size: int = 8192, save_path: Path | None = None) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<cls>", "<mask>"],
    )
    # Train strictly on train_pairs (zero leakage from cal/test)
    def corpus_iter():
        for n, t in train_pairs:
            yield n
            yield t
    tok.train_from_iterator(corpus_iter(), trainer=trainer)
    if save_path is not None:
        tok.save(str(save_path))
    return tok


class ParallelBPEJEPADataset(Dataset):
    def __init__(self, encoded_pairs, max_len=64, mask_prob=0.15):
        self.pairs = encoded_pairs
        self.max_len = max_len
        self.mask_prob = mask_prob

    def _mask(self, ids):
        out = [2] + ids[: self.max_len - 1]
        if self.mask_prob > 0.0:
            for i in range(1, len(out)):
                if random.random() < self.mask_prob:
                    out[i] = 3
        return out

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        n_ids, t_ids = self.pairs[idx]
        return self._mask(n_ids), self._mask(t_ids)


def collate_fixed(batch, max_len=64):
    def pad_seq(seqs):
        ml = min(max_len, max(len(s) for s in seqs))
        out = torch.full((len(seqs), ml), 0, dtype=torch.long)
        mask = torch.ones((len(seqs), ml), dtype=torch.bool)
        for i, s in enumerate(seqs):
            L = min(len(s), ml)
            out[i, :L] = torch.tensor(s[:L], dtype=torch.long)
            mask[i, :L] = False
        return out, mask
    return (*pad_seq([b[0] for b in batch]), *pad_seq([b[1] for b in batch]))


class ScriptJEPAEncoder(nn.Module):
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
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_out))

    def forward(self, ids, key_padding_mask):
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        h = self.norm(self.tr(self.emb(ids) + self.pos(pos), src_key_padding_mask=key_padding_mask))
        valid = (~key_padding_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return self.proj(pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=".")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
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
        for ext, bucket in ((".eng_Latn", pairs_en), (".fra_Latn", pairs_fr)):
            tf = data_dir / f"{stem}{ext}"
            if tf.exists():
                for n, t in zip(nqo_lines, tf.read_text(encoding="utf-8").splitlines()):
                    n, t = unicodedata.normalize("NFC", n.strip()), unicodedata.normalize("NFC", t.strip())
                    if len(n) >= 6 and len(t) >= 6:
                        bucket.append((n, t, stem))

    print(f"[data] nqo-eng={len(pairs_en):,}, nqo-fra={len(pairs_fr):,}", flush=True)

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

    tok_path = work / f"bpe_{args.vocab_size}.json"
    print(f"[tok] Training balanced BPE-{args.vocab_size} strictly on train split...", flush=True)
    tok = train_balanced_bpe(train_pairs, vocab_size=args.vocab_size, save_path=tok_path)

    # Measure tokenization parity on held-out test set
    nqo_lens = [len(tok.encode(n).ids) for n, _ in test_pairs]
    eng_lens = [len(tok.encode(e).ids) for _, e in test_pairs]
    tok_tax = float(np.mean(nqo_lens) / max(np.mean(eng_lens), 1e-8))
    print(f"[tok] Held-out mean tokens: nqo_toned={np.mean(nqo_lens):.2f}, eng_Latn={np.mean(eng_lens):.2f} (tax={tok_tax:.2f}x vs Qwen 5.39x)", flush=True)

    # Pre-encode train pairs once in RAM for fast training
    t_enc = time.time()
    n_encs = tok.encode_batch([n for n, _ in train_pairs])
    t_encs = tok.encode_batch([t for _, t in train_pairs])
    encoded_train = [(a.ids, b.ids) for a, b in zip(n_encs, t_encs)]
    print(f"[tok] Pre-encoded {len(encoded_train):,} pairs in {time.time() - t_enc:.1f}s", flush=True)

    n_heads = 8 if args.d_model % 8 == 0 else 6
    enc = ScriptJEPAEncoder(args.vocab_size, d_model=args.d_model, n_heads=n_heads, n_layers=args.n_layers, d_out=256).to(device)
    pred = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256)).to(device)
    log_tau = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device))
    print(f"[model] vocab={args.vocab_size} | params={sum(p.numel() for p in enc.parameters())/1e6:.2f}M", flush=True)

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
                z = enc(ids, pm)
                vecs.append(z.float().cpu().numpy())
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
        ParallelBPEJEPADataset(encoded_train, max_len=args.max_len),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=lambda b: collate_fixed(b, args.max_len), drop_last=True,
    )
    params = list(enc.parameters()) + list(pred.parameters()) + [log_tau]
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=8e-4, total_steps=args.steps, pct_start=0.08)

    t0, step = time.time(), 0
    enc.train(); pred.train()
    while step < args.steps:
        for n_ids, n_pad, t_ids, t_pad in loader:
            step += 1
            n_ids, n_pad, t_ids, t_pad = n_ids.to(device), n_pad.to(device), t_ids.to(device), t_pad.to(device)
            opt.zero_grad(set_to_none=True)
            zn, zt = enc(n_ids, n_pad), enc(t_ids, t_pad)
            loss_jepa = 0.5 * (F.mse_loss(pred(zn), zt.detach()) + F.mse_loss(pred(zt), zn.detach()))
            scale = log_tau.exp().clamp(max=50.0)
            logits = (F.normalize(zn.float(), dim=-1) @ F.normalize(zt.float(), dim=-1).T) * scale
            labels = torch.arange(len(zn), device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss_sig = 0.5 * (sigreg_loss(zn) + sigreg_loss(zt))
            loss = loss_nce + 0.5 * loss_jepa + 1.0 * loss_sig
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            if device.type == "mps" and step % 50 == 0:
                torch.mps.empty_cache()
            if step % args.eval_every == 0 or step == 1 or step == args.steps:
                m = eval_p4()
                print(
                    f"step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | nce={loss_nce.item():.3f} jepa={loss_jepa.item():.3f} sig={loss_sig.item():.4f} | "
                    f"Raw R@1={m['raw']['R@1']:.3f} R@5={m['raw']['R@5']:.3f} | "
                    f"Proc R@1={m['procrustes']['R@1']:.3f} R@5={m['procrustes']['R@5']:.3f} | er_rat={m['erank_ratio']:.2f}",
                    flush=True,
                )
            if step >= args.steps:
                break

    p4_res = eval_p4()
    p4_res["token_tax_vs_eng"] = round(tok_tax, 4)
    p4_res["mean_tokens_nqo"] = round(float(np.mean(nqo_lens)), 2)
    p4_res["mean_tokens_eng"] = round(float(np.mean(eng_lens)), 2)
    p4_res["gate_p4_pass"] = bool(p4_res["procrustes"]["R@5"] >= 0.60 and p4_res["erank_ratio"] >= 0.75)
    p4_res["elapsed_s"] = round(time.time() - t0, 1)
    p4_res["device"] = str(device)
    p4_res["steps"] = args.steps
    p4_res["batch_size"] = args.batch_size
    (work / "gate_p4_script_jepa_result.json").write_text(json.dumps(p4_res, indent=2))
    torch.save({"enc": enc.state_dict(), "tok_path": str(tok_path), "p4_res": p4_res}, work / "script_jepa_p4.pt")
    print("=== NIP-0016 GATE P4 RECEIPT ===", flush=True)
    print(json.dumps(p4_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
