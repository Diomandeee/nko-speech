#!/bin/bash
# Round 5 step 2 (PREREG-r5.md): one arm per box. Usage: bash run_r5.sh D|E
# 1) phrase vowel spans by forced alignment through round 3 arm A (once per box; idempotent)
# 2) train the arm on r4 words + phrases, round-3 recipe   3) score it, plus round 3 A and round 4, on both held-out sets
set -u; ARM=$1; cd /workspace/t/tt
until [ -s r4/stats.json ] && [ -s phrases/index.jsonl ] && [ -s anchor/index.jsonl ] && [ -s toned_r2_step6000.pt ] && [ -s tone_r3_A_step4000.pt ]; do sleep 20; done
grep -q '"aligned"' phrases/index.jsonl || env PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py align-phrases --ckpt tone_r3_A_step4000.pt --data phrases > ../logs/align_phrases.log 2>&1
tail -1 ../logs/align_phrases.log
echo "R5 $ARM start $(date -u +%FT%TZ)"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 \
  python ../repo-next/tone/teacher/train_tone.py train --init toned_r2_step6000.pt --data r4,phrases --anchor anchor --arm $ARM \
  --steps 4000 --save-every 1000 --workers 24 --out run_$ARM > ../logs/train_$ARM.log 2>&1
grep -q TRAINDONE ../logs/train_$ARM.log || { echo "R5 $ARM TRAIN FAILED"; exit 1; }
mkdir -p eval
E="env PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py eval --data r4,phrases --anchor anchor --tagger tagger.pt"
$E --ckpt run_$ARM/step_4000.pt --out eval/eval_$ARM.json --dump-logits eval/logits_$ARM.npz > ../logs/eval_$ARM.log 2>&1
[ -s eval/eval_r3A.json ] || $E --ckpt tone_r3_A_step4000.pt --out eval/eval_r3A.json > ../logs/eval_r3A.log 2>&1
[ -s tone_r4_step4000.pt ] && { [ -s eval/eval_r4.json ] || $E --ckpt tone_r4_step4000.pt --out eval/eval_r4.json > ../logs/eval_r4.log 2>&1; }
echo "R5 $ARM done $(date -u +%FT%TZ)"; tail -1 ../logs/eval_$ARM.log; tail -1 ../logs/eval_r3A.log
