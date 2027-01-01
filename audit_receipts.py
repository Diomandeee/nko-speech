#!/usr/bin/env python3
"""Independent re-derivation audit for Platonic Tone (Paper 1, rev3).

Reads the 16 primary JSON receipts and recomputes every headline claim
from raw fields, then compares against the manuscript values.
Usage: python3 audit_receipts.py [receipts_dir] [expa_dir] [formal_dir]
Defaults point at the original capture locations; in the public repo
pass eval/receipts/paper1-rev3/ for both receipt dirs.
Exit code 0 iff all checks pass.
"""
import hashlib, json, sys
from pathlib import Path

C41 = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".gemini/antigravity/brain/c41ac2b5-ec37-4cb6-9d7f-6853fe66c456"
EXPA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "Developer/nko-research-program/02-brain-scanner-mac5-results/experiments/A_cross_model_brain_scan/results"
FORMAL = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / "Developer/nko-speech/formal/NKoFormal"

fails = []
def check(name, got, want, tol=0.00055):
    ok = got is not None and abs(got - want) <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got={got} want={want}")
    if not ok: fails.append(name)
def load(d, n):
    return json.loads((d / n).read_text())
def sha16(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

p1b = load(C41, "brainscan_v3_p1b_qwen35_9b_nicolingua.json")
check("toned token tax 5.39x", p1b["token_tax"]["nqo_toned"], 5.39, 0.01)
check("toned raw R@1 chance", p1b["gate_p1b"]["nqo_toned_raw_r1"], 0.0033)
layers = p1b["layers"]
def proc_range(view):
    vals = [layers[str(k)][view]["procrustes_pca"]["256"]["R@1"] for k in (16, 24, 30, 32)]
    return min(vals), max(vals)
lo, hi = proc_range("nqo_toned"); check("toned ProcR@1 L16-32 min", lo, 0.0933); check("toned ProcR@1 L16-32 max", hi, 0.1467)
lo, hi = proc_range("cipher"); check("cipher ProcR@1 L16-32 min", lo, 0.3367); check("cipher ProcR@1 L16-32 max", hi, 0.5233)
check("L8 toned peak", layers["8"]["nqo_toned"]["procrustes_pca"]["256"]["R@1"], 0.2033)
check("L8 cipher peak", layers["8"]["cipher"]["procrustes_pca"]["256"]["R@1"], 0.5933)

v1, v2 = load(C41, "gate_p4_script_jepa_result.json"), load(C41, "gate_p4_v2_script_jepa_result.json")
check("ScriptJEPA v1 raw R@1", v1["raw"]["R@1"], 0.3875)
check("ScriptJEPA v1 Proc R@5", v1["procrustes"]["R@5"], 0.7150)
check("ScriptJEPA v2 raw R@1", v2["raw"]["R@1"], 0.5475)
check("v2/v1-chain 164x vs 9B raw", v2["raw"]["R@1"] / p1b["gate_p1b"]["nqo_toned_raw_r1"], 164.25, 1.5)
check("ScriptJEPA v2 Proc R@5", v2["procrustes"]["R@5"], 0.8450)
check("v2 erank N'Ko", v2["erank_nqo"], 27.76, 0.01)
check("v2 erank parity", v2["erank_ratio"], 0.9039, 0.001)
check("v2 token parity", v2["token_tax_vs_eng"], 0.9762, 0.001)

p3 = load(C41, "gate_p3_v2_rtone_result.json")
base = p3["arm_I_frozen_baseline"]; ali = p3["R_tone_O64_tbu_alignment"]
d = ali.get("O64_probe_marked_acc")
b = base.get("marked_tbu_acc")
check("SVD marked-tone delta +7.52pp", (d - b) * 100 if d is not None and b is not None else None, 7.52, 0.05)

cl1 = load(C41, "closure_stage1_dual_metrics.json")
cl2 = load(C41, "closure_stage2_seed2.json")
w = cl2["two_seed_summary"]["words"]["strict_marked_tbu_acc"]
check("PAWM words strict 2-seed +15.60pp",
      (w["mean"] - w["arm_I"]) * 100, 15.60, 0.05)
check("PAWM words strict 2-seed mean 72.44%", w["mean"] * 100, 72.44, 0.05)

v23 = load(C41, "gate_p2_v23_seed1_v23b_result.json")
check("v2.3b gate erank@500 = 5.70", v23["falsification_gate_step500"].get("erank_ztone"), 5.70, 0.01)
last = v23["erank_every_100"][-1]
check("v2.3b gamma@1500 = 0.0400", last.get("res_scale"), 0.0400, 0.001)

st = load(C41, "closure_stage4_p5_student.json")
cers = [s.get("untoned_cer_no_space") for s in st["sets"].values()]
check("student CER blank collapse (min over splits)", min(cers), 1.0, 0.01)

expected_sha = {
 "qwen3_8b.json": ("e62033f0e88b3b21", EXPA), "qwen25_7b.json": ("c9f21ac2b3442067", EXPA),
 "mistral_7b.json": ("92e93cec52d1766b", EXPA),
 "brainscan_v3_p1b_qwen35_9b_nicolingua.json": ("3d53ac0d7500846a", C41),
 "brainscan_v3_qwen35_9b_flores200.json": ("89cbbbbf77d2642b", C41),
 "nip0015b_r8_baselines.json": ("f1c8b46cfeae12df", C41),
 "gate_p4_script_jepa_result.json": ("46029f0adc93eb20", C41),
 "gate_p4_v2_script_jepa_result.json": ("237dcafea13bd7b4", C41),
 "gate_p3_v2_rtone_result.json": ("9c6fe492ddf40e02", C41),
 "gate_p2_prod_seed1_result.json": ("c0514587a0a581a5", C41),
 "gate_p2_v22_anchored_result.json": ("ecf541380fc8c453", C41),
 "closure_stage1_dual_metrics.json": ("893834d4dff12385", C41),
 "closure_stage2_seed2.json": ("790acfd0dff1bb11", C41),
 "closure_stage3_cross_speaker.json": ("61709234c375debf", C41),
 "closure_stage4_p5_student.json": ("0a885983409d1e08", C41),
 "gate_p2_v23_seed1_v23b_result.json": ("62556d24b5c71516", C41),
 "AtomicTbu.lean": ("6847c6f2db4af922", FORMAL), "CtcCollapse.lean": ("56e6a4a78cf3858e", FORMAL),
 "UnitSphereJepa.lean": ("69b03749140c9be2", FORMAL),
}
for name, (want, d) in expected_sha.items():
    p = d / name
    got = sha16(p) if p.exists() else None
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  sha256[:16] {name}: got={got}")
    if not ok: fails.append(f"sha:{name}")

print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
