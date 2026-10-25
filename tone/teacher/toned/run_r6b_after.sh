#!/bin/bash
# Phase 6b continuation: wait for the running decode to exit, rebuild stats.json from segments_all.jsonl if the
# decoder's final summary failed (numpy types in json), then shuffled control, F, G, evals (same as run_r6b.sh).
set -u; cd /workspace/t/tt
while pgrep -f "selftrain_decode.py" >/dev/null; do sleep 30; done
python3 - <<'PY'
import json, collections
rows = [json.loads(l) for l in open('pseudo/segments_all.jsonl')]; kept = [json.loads(l) for l in open('pseudo/index.jsonl')]
n = len(rows); c = lambda f: sum(1 for r in rows if f(r))
out = {'candidates': n, 'kept': len(kept), 'kept_hours': round(sum(r['dur'] for r in kept) / 3600, 3), 'lessons_with_kept': len({r['lesson'] for r in kept}),
       'rate_lex': round(c(lambda r: r['lex'] >= 0.8) / n, 4), 'rate_conf': round(c(lambda r: r['conf_v'] >= 0.8 and r['conf_l'] >= 0.7) / n, 4),
       'rate_pitch': round(c(lambda r: (r['pitch_n'] or 0) >= 4 and (r['pitch_agree'] or 0) >= 0.65) / n, 4), 'rate_all': round(len(kept) / n, 4),
       'note': 'rebuilt from segments_all.jsonl (decoder summary line failed on numpy types)'}
json.dump(out, open('pseudo/stats.json', 'w'), indent=1); print('DECODE_STATS ' + json.dumps(out))
PY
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
