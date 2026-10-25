#!/bin/bash
# Round 7 (PREREG-r7.md) on one box: decode the Djoko pool with E (lexicon + confidence filters only), shuffled control,
# train H and G, score H, G and E on the Baba held-out sets and the 12 held-out Djoko episodes.
set -u; cd /workspace/t/tt
until [ -s anchor/index.jsonl ] && [ -s r4/stats.json ] && [ -s phrases/index.jsonl ] && [ -s toned_r2_step6000.pt ] && [ -s tone_r5_E_step4000.pt ] \
      && [ "$(find audio_pool -name '*.opus' -o -name '*.webm' | wc -l)" -ge 244 ] && [ "$(find audio_eval -type f | wc -l)" -ge 12 ]; do sleep 30; done
echo "R7 start $(date -u +%FT%TZ)"
if [ ! -s pseudo/stats.json ]; then
  env PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/selftrain_decode.py --ckpt tone_r5_E_step4000.pt \
    --audio audio_pool --lessons r7_pool_ids.txt --lexicon written_lexicon.txt --out pseudo --filters lex,conf > ../logs/decode_r7.log 2>&1
fi
grep "^DECODE_DONE" ../logs/decode_r7.log | cut -c1-700 || { echo "R7 DECODE FAILED"; tail -5 ../logs/decode_r7.log; exit 1; }
python make_shuffled.py pseudo pseudo_shuf
for ARM in H G; do
  DATA=$([ $ARM = H ] && echo r4,phrases,pseudo || echo r4,phrases,pseudo_shuf)
  echo "R7 train $ARM $(date -u +%FT%TZ)"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 \
    python ../repo-next/tone/teacher/train_tone.py train --init toned_r2_step6000.pt --data $DATA --anchor anchor --arm E \
    --steps 4000 --save-every 1000 --workers 16 --out run_$ARM > ../logs/train_$ARM.log 2>&1
  grep -q TRAINDONE ../logs/train_$ARM.log || { echo "R7 $ARM TRAIN FAILED"; tail -3 ../logs/train_$ARM.log; exit 1; }
done
mkdir -p eval
E="env PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/train_tone.py eval --data r4,phrases --anchor anchor --tagger tagger.pt"
for X in H:run_H/step_4000.pt G:run_G/step_4000.pt E:tone_r5_E_step4000.pt; do n=${X%%:*}; c=${X#*:}
  $E --ckpt $c --out eval/eval_$n.json > ../logs/eval_$n.log 2>&1
  env PYTHONWARNINGS=ignore HF_HUB_DISABLE_TELEMETRY=1 python ../repo-next/tone/teacher/transcribe.py --ckpt $c --audio audio_eval --lessons r7_eval_ids.txt \
    --lexicon written_lexicon.txt --out dj_$n --metrics 1 > ../logs/dj_$n.log 2>&1
done
echo "R7 done $(date -u +%FT%TZ)"; for n in H G E; do echo "$n: $(tail -1 ../logs/eval_$n.log | cut -c1-300)"; done
