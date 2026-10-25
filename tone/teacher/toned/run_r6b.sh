#!/bin/bash
# Phase 6b (PREREG-r6b.md) on one box: decode + filter the subset lessons with round 5 E, build the shuffled control,
# train F (words + phrases + pseudo) and G (pseudo marks shuffled), score F, G and E on both held-out sets.
set -u; cd /workspace/t/tt
until [ -s anchor/index.jsonl ] && [ -s r4/stats.json ] && [ -s phrases/index.jsonl ] && [ -s toned_r2_step6000.pt ] && [ -s tone_r5_E_step4000.pt ] \
      && [ "$(ls audio/*.mka 2>/dev/null | wc -l)" -ge 123 ]; do sleep 30; done
echo "R6B start $(date -u +%FT%TZ)"
[ -s pseudo/stats.json ] || env PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/selftrain_decode.py \
  --ckpt tone_r5_E_step4000.pt --audio audio --lessons r6b_subset_lessons.txt --lexicon written_lexicon.txt --out pseudo > ../logs/decode_r6b.log 2>&1
grep -q "^DECODE_DONE" ../logs/decode_r6b.log || { echo "R6B DECODE FAILED"; tail -5 ../logs/decode_r6b.log; exit 1; }
tail -1 ../logs/decode_r6b.log | cut -c1-600
python make_shuffled.py pseudo pseudo_shuf
for ARM in F G; do
  DATA=$([ $ARM = F ] && echo r4,phrases,pseudo || echo r4,phrases,pseudo_shuf)
  echo "R6B train $ARM $(date -u +%FT%TZ)"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 \
    python ../repo-next/tone/teacher/train_tone.py train --init toned_r2_step6000.pt --data $DATA --anchor anchor --arm E \
    --steps 4000 --save-every 1000 --workers 24 --out run_$ARM > ../logs/train_$ARM.log 2>&1
  grep -q TRAINDONE ../logs/train_$ARM.log || { echo "R6B $ARM TRAIN FAILED"; exit 1; }
done
mkdir -p eval
E="env PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py eval --data r4,phrases --anchor anchor --tagger tagger.pt"
$E --ckpt run_F/step_4000.pt --out eval/eval_F.json > ../logs/eval_F.log 2>&1
$E --ckpt run_G/step_4000.pt --out eval/eval_G.json > ../logs/eval_G.log 2>&1
$E --ckpt tone_r5_E_step4000.pt --out eval/eval_E.json > ../logs/eval_E.log 2>&1
echo "R6B done $(date -u +%FT%TZ)"; for x in F G E; do echo "$x: $(tail -1 ../logs/eval_$x.log | cut -c1-400)"; done
