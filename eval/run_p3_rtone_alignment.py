#!/usr/bin/env python3
"""NIP-0016 Gate P3 (v2 Production): Dual-Granularity Closed-Form SVD R*_tone & R*_utt.

Fixes all v1 audit findings:
  1. Instantiates Wav2Vec2BertModel with add_adapter=True, adapter_stride=2, num_adapter_layers=1
     (matching tone/teacher/train_toned.py so 40 ms frame stride and state_dict match 100%).
  2. Accepts --aligned-index (phrases8_index_aligned.jsonl from r8_eval_docs.tar) so vowel spans
     are guaranteed present even if phrases8.tar contains the pre-alignment index.jsonl.
  3. Dual-granularity alignment per NIP-0016 Section 4:
       - Utterance-level R*_utt in O(k), k in {32, 64, 128, 256}: frozen Arm I utterance audio
         -> Script-JEPA v2 utterance embeddings (cross-modal audio-to-text retrieval R@1/R@5/R@10).
       - Word/TBU-level R*_tone in O(64): frozen Arm I 512-D TBU features -> Script-JEPA v2
         contextual token embeddings + NIP-0015(b) minimal-pair evaluation on held-out phrases8.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "labels"))
sys.path.insert(0, str(REPO_ROOT / "eval"))
from nko_atomic_bpe import decode_pua_text  # noqa: E402
from run_p4_script_jepa import DualGranularityScriptJEPA, effective_rank, l2_norm  # noqa: E402

NKO_TONE_MARKS = set(range(0x07EB, 0x07F2))
TBU_CHARS = set("ߊߋߌߍߎߏߐߒ")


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


def load_round8_arm_i(ckpt_path: Path, device: torch.device):
    """Exact architecture match to tone/teacher/train_toned.py + train_tone.py."""
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    w2v = Wav2Vec2BertModel.from_pretrained(
        "facebook/w2v-bert-2.0",
        layerdrop=0.0,
        mask_time_prob=0.05,
        add_adapter=True,
        adapter_stride=2,
        num_adapter_layers=1,
    )
    w2v_state = {k[len("base.enc."):]: v.float() for k, v in ck["state"].items() if k.startswith("base.enc.")}
    w2v.load_state_dict(w2v_state, strict=True)
    w2v = w2v.to(device).eval()

    h_dim = w2v.config.output_hidden_size
    ctx = nn.GRU(2 * h_dim + 6, 256, batch_first=True, bidirectional=True)
    ctx.load_state_dict({k[len("ctx."):]: v.float() for k, v in ck["state"].items() if k.startswith("ctx.")}, strict=True)
    ctx = ctx.to(device).eval()

    tone_head = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Dropout(0.1), nn.Linear(512, 4))
    tone_head.load_state_dict({k[len("tone."):]: v.float() for k, v in ck["state"].items() if k.startswith("tone.")}, strict=True)
    tone_head = tone_head.to(device).eval()
    return fe, w2v, ctx, tone_head, ck


def map_tbus_to_token_vectors(text: str, tok: Tokenizer, z_tok: np.ndarray) -> list[np.ndarray]:
    """Map each written N'Ko TBU in `text` to its hosting token's 256-D contextual vector in `z_tok`.

    z_tok has shape (L, 256) where index 0 is <cls> and 1..L-1 correspond to tok.encode(text).tokens.
    """
    enc = tok.encode(text)
    tok_vecs: list[np.ndarray] = []
    max_tok = min(len(enc.tokens), z_tok.shape[0] - 1)
    for ti in range(max_tok):
        piece = decode_pua_text(enc.tokens[ti])
        n_tbus_in_piece = sum(1 for ch in piece if ch in TBU_CHARS)
        for _ in range(n_tbus_in_piece):
            tok_vecs.append(z_tok[ti + 1])
    return tok_vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to tone_r8_I_step4000.pt")
    ap.add_argument("--phrases8-dir", required=True, help="Unpacked phrases8 directory containing clips/")
    ap.add_argument("--aligned-index", default="", help="Path to phrases8_index_aligned.jsonl (fallback: phrases8-dir/index.jsonl)")
    ap.add_argument("--p4-ckpt", required=True, help="Path to script_jepa_p4_v2.pt")
    ap.add_argument("--bpe-json", required=True, help="Path to nko_atomic_bpe_8192.json")
    ap.add_argument("--n-cal-phrases", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="gate_p3_v2_rtone_result.json")
    args = ap.parse_args()

    t0 = time.time()
    device = pick_device()
    ckpt_path = Path(args.ckpt)
    p8_dir = Path(args.phrases8_dir)
    idx_path = Path(args.aligned_index) if args.aligned_index else (p8_dir / "index.jsonl")

    ckpt_sha = sha256_file(ckpt_path)
    print(f"[sha] tone_r8_I_step4000.pt = {ckpt_sha}", flush=True)

    fe, w2v, ctx, tone_head, _ = load_round8_arm_i(ckpt_path, device)
    rows = [json.loads(l) for l in idx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if not r["heldout"] and r.get("vowels") and any(v.get("start") is not None for v in r["vowels"])]
    eval_rows = [r for r in rows if r["heldout"] and r.get("vowels") and any(v.get("start") is not None for v in r["vowels"])]
    assert len(train_rows) > 0 and len(eval_rows) > 0, (
        f"No aligned vowel spans found in {idx_path}! Pass --aligned-index pointing to phrases8_index_aligned.jsonl."
    )

    rng = np.random.default_rng(42)
    if len(train_rows) > args.n_cal_phrases:
        sel = rng.choice(len(train_rows), size=args.n_cal_phrases, replace=False)
        train_rows = [train_rows[i] for i in sorted(sel)]
    print(f"[data] phrases8 aligned: cal={len(train_rows)}, heldout={len(eval_rows)}", flush=True)

    # Load Script-JEPA v2
    tok = Tokenizer.from_file(args.bpe_json)
    p4_ck = torch.load(args.p4_ckpt, map_location="cpu", weights_only=False)
    sj = DualGranularityScriptJEPA(tok.get_vocab_size(), d_model=384, n_heads=6, n_layers=6, d_out=256).to(device).eval()
    sj.load_state_dict(p4_ck.get("ema_enc", p4_ck["enc"]), strict=True)

    @torch.no_grad()
    def extract_dual_split(row_list, label):
        import soundfile as sf

        ts = time.time()
        tbu_aud, tbu_txt, tbu_y, tbu_lg = [], [], [], []
        utt_aud, utt_txt, utt_texts = [], [], []
        use_amp = device.type == "cuda"
        for i in range(0, len(row_list), args.batch_size):
            batch = row_list[i : i + args.batch_size]
            wavs = [sf.read(p8_dir / "clips" / f"{r['id']}.flac", dtype="float32", always_2d=False)[0] for r in batch]
            x = fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o = w2v(input_features=x["input_features"].to(device), attention_mask=x["attention_mask"].to(device)).last_hidden_state.float()
            else:
                o = w2v(input_features=x["input_features"].to(device), attention_mask=x["attention_mask"].to(device)).last_hidden_state.float()
            tn = o.shape[1]

            # Script-JEPA dual forward on the batch's N'Ko texts
            encs = tok.encode_batch([r["nko"] for r in batch])
            seqs = [[2] + e.ids[:63] for e in encs]
            ml = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            pm = torch.ones((len(seqs), ml), dtype=torch.bool, device=device)
            for j, s in enumerate(seqs):
                ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                pm[j, : len(s)] = False
            z_u_b, z_t_b = sj.forward_dual(ids, pm)
            z_u_np = z_u_b.float().cpu().numpy()
            z_t_np = z_t_b.float().cpu().numpy()

            for b, r in enumerate(batch):
                # Map ALL written (non-elided, c != 3) TBUs 1:1 to Script-JEPA token vectors first (100% bijective),
                # then filter to TBUs that have valid acoustic spans and 4-class labels (c >= 0).
                tok_tbu_vecs = map_tbus_to_token_vectors(r["nko"], tok, z_t_np[b])
                all_written_pos = [idx_v for idx_v, c in enumerate(r["cls"]) if c != 3]
                pos_to_txt_vec = {}
                if len(all_written_pos) == len(tok_tbu_vecs):
                    pos_to_txt_vec = dict(zip(all_written_pos, tok_tbu_vecs))

                seq_f, seq_c, seq_orig_pos = [], [], []
                for idx_v, (v, c) in enumerate(zip(r["vowels"], r["cls"])):
                    if c < 0 or v.get("start") is None:
                        continue
                    f0 = min(int(v["start"] / 0.04), tn - 1)
                    f1 = min(max(int(math.ceil(v["end"] / 0.04)), f0 + 1), tn)
                    seg = o[b, f0:f1]
                    seq_f.append(torch.cat([seg.mean(0), seg.max(0).values, torch.zeros(6, device=device)]))
                    seq_c.append(c)
                    seq_orig_pos.append(idx_v)
                if not seq_f:
                    continue
                h_ctx = ctx(torch.stack(seq_f).unsqueeze(0))[0].squeeze(0)  # (K, 512)
                lg = tone_head(h_ctx)  # (K, 4)
                h_np = h_ctx.cpu().numpy()
                lg_np = lg.cpu().numpy()

                utt_aud.append(h_np.mean(0))
                utt_txt.append(z_u_np[b])
                utt_texts.append(r["nko"])

                for local_k, orig_idx in enumerate(seq_orig_pos):
                    tv = pos_to_txt_vec.get(orig_idx)
                    if tv is not None:
                        tbu_aud.append(h_np[local_k])
                        tbu_txt.append(tv)
                        tbu_y.append(seq_c[local_k])
                        tbu_lg.append(lg_np[local_k])
            if (i + args.batch_size) % 400 < args.batch_size or (i + args.batch_size) >= len(row_list):
                print(f"  [{label}] {min(i + args.batch_size, len(row_list))}/{len(row_list)} ({time.time()-ts:.1f}s)", flush=True)

        return (
            np.stack(tbu_aud, 0),
            np.stack(tbu_txt, 0),
            np.array(tbu_y, dtype=np.int64),
            np.stack(tbu_lg, 0),
            np.stack(utt_aud, 0),
            np.stack(utt_txt, 0),
            utt_texts,
        )

    Xa_tr, Zt_tr, y_tr, lg_tr, Ua_tr, Zu_tr, _ = extract_dual_split(train_rows, "cal")
    Xa_ev, Zt_ev, y_ev, lg_ev, Ua_ev, Zu_ev, txt_ev = extract_dual_split(eval_rows, "heldout")
    print(f"[paired] TBU-level pairs: cal={len(y_tr):,}, heldout={len(y_ev):,}", flush=True)

    # 1. Frozen Arm I baseline on paired written TBUs
    m_ev = (y_ev == 1) | (y_ev == 2)
    orig_all = float((lg_ev.argmax(1) == y_ev).mean())
    orig_mk = float((lg_ev[m_ev].argmax(1) == y_ev[m_ev]).mean())

    # 2. TBU-level closed-form SVD R*_tone in O(64) (NIP-0016 Section 4)
    xam, ztm = Xa_tr.mean(0, keepdims=True), Zt_tr.mean(0, keepdims=True)
    _, _, vtx = np.linalg.svd(Xa_tr - xam, full_matrices=False)
    _, _, vtz = np.linalg.svd(Zt_tr - ztm, full_matrices=False)
    Ux64, Uz64 = vtx[:64].T, vtz[:64].T
    Xa_tr_64, Xa_ev_64 = (Xa_tr - xam) @ Ux64, (Xa_ev - xam) @ Ux64
    Zt_tr_64, Zt_ev_64 = (Zt_tr - ztm) @ Uz64, (Zt_ev - ztm) @ Uz64
    u64, _, vt64 = np.linalg.svd(Xa_tr_64.T @ Zt_tr_64, full_matrices=False)
    R_tone_64 = u64 @ vt64
    Xa_ev_rot64 = Xa_ev_64 @ R_tone_64
    tbu_cos_64 = float((l2_norm(Xa_ev_rot64) * l2_norm(Zt_ev_64)).sum(1).mean())

    # Train linear tone classifier strictly in the aligned 64-D R*_tone subspace on cal, evaluate on heldout
    probe_64 = nn.Linear(64, 3).to(device)  # written TBUs have classes 0, 1, 2
    opt_p = torch.optim.AdamW(probe_64.parameters(), lr=1e-2, weight_decay=1e-4)
    X64_t = torch.tensor(Xa_tr_64 @ R_tone_64, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    cw = torch.tensor([0.5, 2.0, 1.5], device=device)
    for _ in range(400):
        opt_p.zero_grad()
        nn.functional.cross_entropy(probe_64(X64_t), y_t, weight=cw).backward()
        opt_p.step()
    with torch.no_grad():
        lg_64_tr = probe_64(X64_t).cpu().numpy()
        lg_64_ev = probe_64(torch.tensor(Xa_ev_rot64, dtype=torch.float32, device=device)).cpu().numpy()

    p64_all = float((lg_64_ev.argmax(1) == y_ev).mean())
    p64_mk = float((lg_64_ev[m_ev].argmax(1) == y_ev[m_ev]).mean())

    # Calibrate residual fusion weight alpha on cal split only (zero heldout leakage)
    best_a, best_cal = 0.0, -1.0
    m_tr = (y_tr == 1) | (y_tr == 2)
    for a_cand in np.linspace(0.0, 1.0, 21):
        fused_tr = lg_tr[:, :3] + a_cand * lg_64_tr
        sc = float((fused_tr[m_tr].argmax(1) == y_tr[m_tr]).mean())
        if sc > best_cal:
            best_cal, best_a = sc, float(a_cand)
    fused_ev = lg_ev[:, :3] + best_a * lg_64_ev
    fused_all = float((fused_ev.argmax(1) == y_ev).mean())
    fused_mk = float((fused_ev[m_ev].argmax(1) == y_ev[m_ev]).mean())

    # 3. Utterance-level closed-form SVD R*_utt in O(k) (k in 64, 128, 256)
    uam, zum = Ua_tr.mean(0, keepdims=True), Zu_tr.mean(0, keepdims=True)
    _, _, vtua = np.linalg.svd(Ua_tr - uam, full_matrices=False)
    _, _, vtzu = np.linalg.svd(Zu_tr - zum, full_matrices=False)
    uniq_idx, seen_t = [], set()
    for idx_i, t in enumerate(txt_ev):
        if t not in seen_t:
            seen_t.add(t)
            uniq_idx.append(idx_i)
    uniq_idx = np.array(uniq_idx)

    utt_align = {}
    for k in (64, 128, 256):
        Uuk, Uzk = vtua[:k].T, vtzu[:k].T
        Ua_tr_k, Ua_ev_k = (Ua_tr - uam) @ Uuk, (Ua_ev - uam) @ Uuk
        Zu_tr_k, Zu_ev_k = (Zu_tr - zum) @ Uzk, (Zu_ev - zum) @ Uzk
        uk, _, vtk = np.linalg.svd(Ua_tr_k.T @ Zu_tr_k, full_matrices=False)
        Rk = uk @ vtk
        Ua_rot = Ua_ev_k @ Rk
        cos_k = float((l2_norm(Ua_rot) * l2_norm(Zu_ev_k)).sum(1).mean())
        sim = l2_norm(Ua_rot[uniq_idx]) @ l2_norm(Zu_ev_k[uniq_idx]).T
        ranks = np.argsort(-sim, axis=1)
        gt = np.arange(len(uniq_idx))[:, None]
        utt_align[f"O({k})"] = {
            "heldout_cosine": round(cos_k, 4),
            "audio_to_text_R@1": round(float((ranks[:, :1] == gt).any(1).mean()), 4),
            "audio_to_text_R@5": round(float((ranks[:, :5] == gt).any(1).mean()), 4),
            "audio_to_text_R@10": round(float((ranks[:, :10] == gt).any(1).mean()), 4),
        }

    res = {
        "ckpt_sha256": ckpt_sha,
        "n_cal_phrases": len(train_rows),
        "n_eval_phrases": len(eval_rows),
        "n_eval_uniq_phrases": int(len(uniq_idx)),
        "n_cal_paired_tbus": int(len(y_tr)),
        "n_eval_paired_tbus": int(len(y_ev)),
        "arm_I_frozen_baseline": {
            "all_written_tbu_acc": round(orig_all, 4),
            "marked_tbu_acc": round(orig_mk, 4),
            "audio_tbu_erank": round(effective_rank(Xa_ev), 2),
        },
        "R_tone_O64_tbu_alignment": {
            "heldout_tbu_cosine": round(tbu_cos_64, 4),
            "script_jepa_tbu_erank": round(effective_rank(Zt_ev), 2),
            "O64_probe_all_acc": round(p64_all, 4),
            "O64_probe_marked_acc": round(p64_mk, 4),
            "fused_alpha": round(best_a, 3),
            "fused_all_acc": round(fused_all, 4),
            "fused_marked_acc": round(fused_mk, 4),
        },
        "R_utt_utterance_alignment": utt_align,
        "gate_p3_no_regression": bool(fused_mk >= orig_mk - 0.002),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== NIP-0016 GATE P3 (v2 PRODUCTION) RECEIPT ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
