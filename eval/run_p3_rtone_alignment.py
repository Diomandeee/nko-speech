#!/usr/bin/env python3
"""NIP-0016 Gate P3: Closed-Form SVD R*_tone Aligning Frozen Round 8 Arm I to Script-JEPA.

Runs on CUDA or Apple MPS (fp32 for BiGRU compatibility).
1. Extracts frozen 512-D BiGRU TBU embeddings + original 4-class logits from Round 8 Arm I
   (tone_r8_I_step4000.pt) over phrases8 (train_cal + all 865 held-out phrases).
2. Embeds each phrase's toned N'Ko word context (and tone-stripped counterfactual) with
   our Gate-P4-passed Script-JEPA (script_jepa_p4.pt + bpe_8192.json).
3. Fits closed-form SVD orthogonal rotation R*_tone in O(k) for k in {16, 32, 64} strictly
   on train_cal (zero leakage).
4. Evaluates cross-modal alignment cosine, held-out retrieval, effective rank, and
   downstream marked-vowel tone accuracy + linear/orthogonal tone probe on held-out phrases8.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel


NKO_TONE_MARKS = set(range(0x07EB, 0x07F2))


def strip_tones(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFC", s) if ord(ch) not in NKO_TONE_MARKS)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def effective_rank(x: np.ndarray) -> float:
    xc = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    p = s ** 2
    p = p / np.maximum(p.sum(), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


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
    ap.add_argument("--ckpt", required=True, help="Path to tone_r8_I_step4000.pt")
    ap.add_argument("--phrases8-dir", required=True, help="Unpacked phrases8 dir containing index.jsonl and clips/")
    ap.add_argument("--p4-ckpt", required=True, help="Path to script_jepa_p4.pt")
    ap.add_argument("--bpe-json", required=True, help="Path to bpe_8192.json")
    ap.add_argument("--n-cal-phrases", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="gate_p3_rtone_result.json")
    args = ap.parse_args()

    t0 = time.time()
    device = pick_device()
    print(f"[env] device={device}", flush=True)

    ckpt_path = Path(args.ckpt)
    p8_dir = Path(args.phrases8_dir)
    print(f"[sha] Computing SHA-256 of {ckpt_path.name}...", flush=True)
    ckpt_sha = sha256_file(ckpt_path)
    print(f"[sha] tone_r8_I_step4000.pt = {ckpt_sha}", flush=True)

    # 1. Load frozen Round 8 Arm I
    print("[model] Loading Round 8 Arm I (w2v-bert-2.0 + BiGRU ctx + tone head)...", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    w2v = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
    w2v.load_state_dict({k[len("base.enc."):]: v.float() for k, v in ck["state"].items() if k.startswith("base.enc.")}, strict=True)
    w2v = w2v.to(device).eval()

    H = w2v.config.output_hidden_size
    ctx = nn.GRU(2 * H + 6, 256, batch_first=True, bidirectional=True)
    ctx.load_state_dict({k[len("ctx."):]: v.float() for k, v in ck["state"].items() if k.startswith("ctx.")})
    ctx = ctx.to(device).eval()

    tone_head = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 4))
    tone_head.load_state_dict({k[len("tone."):]: v.float() for k, v in ck["state"].items() if k.startswith("tone.")})
    tone_head = tone_head.to(device).eval()

    # 2. Load phrases8 index
    rows = [json.loads(l) for l in (p8_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if not r["heldout"] and r.get("vowels") and any(v.get("start") is not None for v in r["vowels"])]
    eval_rows = [r for r in rows if r["heldout"] and r.get("vowels") and any(v.get("start") is not None for v in r["vowels"])]
    # Deterministic subsample of train_rows for calibration
    rng = np.random.default_rng(42)
    if len(train_rows) > args.n_cal_phrases:
        idx = rng.choice(len(train_rows), size=args.n_cal_phrases, replace=False)
        train_rows = [train_rows[i] for i in sorted(idx)]
    print(f"[data] phrases8: cal={len(train_rows)}, heldout={len(eval_rows)}", flush=True)

    @torch.no_grad()
    def extract_split(row_list, label):
        t_s = time.time()
        tbu_feats, tbu_labels, tbu_logits, utt_feats, utt_texts = [], [], [], [], []
        for i in range(0, len(row_list), args.batch_size):
            batch = row_list[i : i + args.batch_size]
            wavs = [sf.read(p8_dir / "clips" / f"{r['id']}.flac", dtype="float32", always_2d=False)[0] for r in batch]
            x = fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
            o = w2v(input_features=x["input_features"].to(device), attention_mask=x["attention_mask"].to(device)).last_hidden_state.float()
            Tn = o.shape[1]
            for b, r in enumerate(batch):
                seq_f, seq_c = [], []
                for v, c in zip(r["vowels"], r["cls"]):
                    if c < 0 or v.get("start") is None:
                        continue
                    f0 = min(int(v["start"] / 0.04), Tn - 1)
                    f1 = min(max(int(math.ceil(v["end"] / 0.04)), f0 + 1), Tn)
                    seg = o[b, f0:f1]
                    seq_f.append(torch.cat([seg.mean(0), seg.max(0).values, torch.zeros(6, device=device)]))
                    seq_c.append(c)
                if not seq_f:
                    continue
                h_ctx = ctx(torch.stack(seq_f).unsqueeze(0))[0].squeeze(0)  # (K, 512)
                lg = tone_head(h_ctx)  # (K, 4)
                h_np = h_ctx.cpu().numpy()
                tbu_feats.append(h_np)
                tbu_logits.append(lg.cpu().numpy())
                tbu_labels.extend(seq_c)
                utt_feats.append(h_np.mean(axis=0))
                utt_texts.append(r["nko"])
            if device.type == "mps" and (i // args.batch_size) % 25 == 0:
                torch.mps.empty_cache()
            if (i + args.batch_size) % 200 < args.batch_size or (i + args.batch_size) >= len(row_list):
                print(f"  [{label}] {min(i + args.batch_size, len(row_list))}/{len(row_list)} ({time.time() - t_s:.1f}s)", flush=True)
        return (
            np.concatenate(tbu_feats, axis=0),
            np.array(tbu_labels, dtype=np.int64),
            np.concatenate(tbu_logits, axis=0),
            np.stack(utt_feats, axis=0),
            utt_texts,
        )

    X_tr, y_tr, lg_tr, U_tr, txt_tr = extract_split(train_rows, "cal")
    X_ev, y_ev, lg_ev, U_ev, txt_ev = extract_split(eval_rows, "heldout")

    # Free w2v-bert memory before loading Script-JEPA
    del w2v, ctx, tone_head
    if device.type == "mps":
        torch.mps.empty_cache()

    # Baseline Round 8 Arm I metrics on held-out phrases8 TBUs
    pred_orig = lg_ev.argmax(axis=1)
    m_ev = (y_ev == 1) | (y_ev == 2)
    orig_all_acc = float((pred_orig == y_ev).mean())
    orig_marked_acc = float((pred_orig[m_ev] == y_ev[m_ev]).mean())
    print(f"[baseline] Frozen Round 8 Arm I held-out TBUs (N={len(y_ev)}): all={orig_all_acc:.4f}, marked(H/L)={orig_marked_acc:.4f}", flush=True)

    # 3. Embed phrase texts with Gate-P4-passed Script-JEPA
    print("[script-jepa] Loading script_jepa_p4.pt + bpe_8192.json...", flush=True)
    tok = Tokenizer.from_file(args.bpe_json)
    p4_ck = torch.load(args.p4_ckpt, map_location="cpu", weights_only=False)
    sj = ScriptJEPAEncoder(tok.get_vocab_size(), d_model=384, n_heads=6, n_layers=6, d_out=256).to(device).eval()
    sj.load_state_dict(p4_ck["enc"], strict=True)

    @torch.no_grad()
    def embed_texts(texts):
        vecs = []
        for i in range(0, len(texts), 128):
            encs = tok.encode_batch(texts[i : i + 128])
            seqs = [[2] + e.ids[:63] for e in encs]
            ml = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), ml), 0, dtype=torch.long, device=device)
            pm = torch.ones((len(seqs), ml), dtype=torch.bool, device=device)
            for j, s in enumerate(seqs):
                ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                pm[j, : len(s)] = False
            vecs.append(sj(ids, pm).float().cpu().numpy())
        return np.concatenate(vecs, axis=0)

    Z_tr = embed_texts(txt_tr)
    Z_ev = embed_texts(txt_ev)
    Z_ev_untoned = embed_texts([strip_tones(t) for t in txt_ev])
    tone_sensitivity_cos = float((l2_norm(Z_ev) * l2_norm(Z_ev_untoned)).sum(axis=1).mean())

    # 4. Closed-form SVD orthogonal alignment R*_k in O(k) for k in {16, 32, 64}
    # Utterance-level audio (U: 512-D) <-> Script-JEPA toned N'Ko text (Z: 256-D)
    um, zm = U_tr.mean(0, keepdims=True), Z_tr.mean(0, keepdims=True)
    _, _, vtu = np.linalg.svd(U_tr - um, full_matrices=False)
    _, _, vtz = np.linalg.svd(Z_tr - zm, full_matrices=False)

    # Deduplicate held-out texts for exact audio->text retrieval evaluation
    uniq_idx = []
    seen_t = set()
    for idx_i, t in enumerate(txt_ev):
        if t not in seen_t:
            seen_t.add(t)
            uniq_idx.append(idx_i)
    uniq_idx = np.array(uniq_idx)

    align_res = {}
    for k in (16, 32, 64):
        Uu, Uz = vtu[:k].T, vtz[:k].T
        U_tr_k, U_ev_k = (U_tr - um) @ Uu, (U_ev - um) @ Uu
        Z_tr_k, Z_ev_k = (Z_tr - zm) @ Uz, (Z_ev - zm) @ Uz
        u_s, _, vt_s = np.linalg.svd(U_tr_k.T @ Z_tr_k, full_matrices=False)
        R_k = u_s @ vt_s
        U_ev_rot = U_ev_k @ R_k
        cos_k = float((l2_norm(U_ev_rot) * l2_norm(Z_ev_k)).sum(axis=1).mean())
        # Audio -> Text retrieval on deduplicated held-out phrases
        sim = l2_norm(U_ev_rot[uniq_idx]) @ l2_norm(Z_ev_k[uniq_idx]).T
        ranks = np.argsort(-sim, axis=1)
        gt = np.arange(len(uniq_idx))[:, None]
        r1 = float((ranks[:, :1] == gt).any(axis=1).mean())
        r5 = float((ranks[:, :5] == gt).any(axis=1).mean())
        r10 = float((ranks[:, :10] == gt).any(axis=1).mean())
        align_res[f"O({k})"] = {
            "heldout_cosine": round(cos_k, 4),
            "audio_to_text_R@1": round(r1, 4),
            "audio_to_text_R@5": round(r5, 4),
            "audio_to_text_R@10": round(r10, 4),
        }
        print(f"  [R*_tone {f'O({k})'}] cos={cos_k:.4f} | Audio->Script-JEPA (N={len(uniq_idx)}): R@1={r1:.4f} R@5={r5:.4f} R@10={r10:.4f}", flush=True)

    # 5. Linear probe on 64-D PCA-projected frozen Arm I TBU features vs full 512-D Arm I
    # Checks how much tonal information lives strictly inside the top-64 orthogonal subspace
    xm = X_tr.mean(0, keepdims=True)
    _, _, vtx = np.linalg.svd(X_tr - xm, full_matrices=False)
    Ux64 = vtx[:64].T
    X_tr_64 = torch.tensor((X_tr - xm) @ Ux64, dtype=torch.float32, device=device)
    X_ev_64 = torch.tensor((X_ev - xm) @ Ux64, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    probe = nn.Linear(64, 4).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-4)
    w_cls = torch.tensor([0.5, 2.0, 1.5, 1.0], device=device)
    for _ in range(300):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(probe(X_tr_64), y_tr_t, weight=w_cls)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p64 = probe(X_ev_64).argmax(dim=1).cpu().numpy()
    p64_all = float((p64 == y_ev).mean())
    p64_marked = float((p64[m_ev] == y_ev[m_ev]).mean())
    print(f"[subspace-64] Linear probe on top-64 orthogonal subspace: all={p64_all:.4f}, marked(H/L)={p64_marked:.4f}", flush=True)

    res = {
        "ckpt_sha256": ckpt_sha,
        "n_cal_phrases": len(train_rows),
        "n_eval_phrases": len(eval_rows),
        "n_eval_uniq_phrases": int(len(uniq_idx)),
        "n_cal_tbus": int(len(y_tr)),
        "n_eval_tbus": int(len(y_ev)),
        "arm_I_frozen_baseline": {
            "all_tbu_acc": round(orig_all_acc, 4),
            "marked_tbu_acc": round(orig_marked_acc, 4),
            "tbu_erank": round(effective_rank(X_ev), 2),
        },
        "top64_orthogonal_probe": {
            "all_tbu_acc": round(p64_all, 4),
            "marked_tbu_acc": round(p64_marked, 4),
        },
        "script_jepa_p4": {
            "phrase_erank": round(effective_rank(Z_ev), 2),
            "toned_vs_untoned_cos": round(tone_sensitivity_cos, 4),
        },
        "closed_form_R_star_alignment": align_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== NIP-0016 GATE P3 RECEIPT ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
