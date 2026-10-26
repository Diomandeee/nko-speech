#!/bin/bash
# Round 8 step 2 (PREREG-r8.md) on one box: align the new phrases through round 5 E, train I on words + r5 phrases +
# r8 phrases, score I and E on Baba words, the round-5 phrase set and the round-8 held-out phrase set.
set -u; cd /workspace/t/tt
until [ -s anchor/index.jsonl ] && [ -s r4/stats.json ] && [ -s phrases/index.jsonl ] && [ -s phrases8/stats.json ] \
      && [ -s toned_r2_step6000.pt ] && [ -s tone_r5_E_step4000.pt ]; do sleep 30; done
echo "R8 start $(date -u +%FT%TZ)"
grep -q '"aligned"' phrases8/index.jsonl || env PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py \
  align-phrases --ckpt tone_r5_E_step4000.pt --data phrases8 > ../logs/align8.log 2>&1
tail -1 ../logs/align8.log
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 \
  python ../repo-next/tone/teacher/train_tone.py train --init toned_r2_step6000.pt --data r4,phrases,phrases8 --anchor anchor --arm E \
  --steps 4000 --save-every 1000 --workers 16 --out run_I > ../logs/train_I.log 2>&1
grep -q TRAINDONE ../logs/train_I.log || { echo "R8 TRAIN FAILED"; tail -3 ../logs/train_I.log; exit 1; }
mkdir -p eval
E="env PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py eval --data r4,phrases,phrases8 --anchor anchor --tagger tagger.pt"
$E --ckpt run_I/step_4000.pt --out eval/eval_I.json > ../logs/eval_I.log 2>&1
$E --ckpt tone_r5_E_step4000.pt --out eval/eval_E.json > ../logs/eval_E.log 2>&1
echo "R8 done $(date -u +%FT%TZ)"; for n in I E; do echo "$n: $(tail -1 ../logs/eval_$n.log | cut -c1-500)"; done
