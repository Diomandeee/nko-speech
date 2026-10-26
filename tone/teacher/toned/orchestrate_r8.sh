#!/bin/bash
# Mac4-side driver for round 8: wait for the window harvest, build phrases, apply the go rule, rent an A100, stage, run
# run_r8.sh, pull results and checkpoint, destroy the box. Every step logs to r8_orchestrate.log.
set -u; W=~/Developer/nko-speech-work; T=$W/train-toned; cd $T
log() { echo "[$(date -u +%T)] $*"; }
until grep -q '^WINDOWS_DONE' r8_windows.log; do sleep 30; done; log "windows done"
[ -s r8/phrases8/stats.json ] || python3 build_r8.py --windows r8/windows --r5 r5/phrases/index.jsonl --audio $W/baba/audio $W/baba/audio-v2 --out r8/phrases8 > r8_build.log 2>&1
log "build: $(tr '\n' ' ' < r8/phrases8/stats.json | cut -c1-300)"
H8=$(python3 -c "import json;print(json.load(open('r8/phrases8/stats.json'))['hours'])"); R5H=2.9
python3 -c "import sys;sys.exit(0 if float('$H8') >= 6.0 else 1)" || { log "NO-GO: phrase hours $H8 < 6.0 (PREREG-r8)"; echo R8_NOGO; exit 0; }
log "GO: $H8 h of phrases"
AH="Authorization: Bearer $(tr -d ' \n\r' < ~/.vast_api_key)"
Q=$(python3 -c "import json,urllib.parse;print(urllib.parse.quote(json.dumps({'num_gpus':{'eq':1},'gpu_name':{'in':['A100 PCIE','A100 SXM4','H100 PCIE','H100 SXM','H100 NVL','L40S']},'gpu_ram':{'gte':40000},'rentable':{'eq':True},'reliability2':{'gte':0.98},'disk_space':{'gte':80},'inet_down':{'gte':500},'inet_up':{'gte':100},'cpu_cores_effective':{'gte':16},'cpu_ram':{'gte':60000},'order':[['dph_total','asc']],'type':'on-demand','limit':8})))")
BAD=""; OK=0
for attempt in 1 2 3 4; do
  curl -s -o /tmp/r8off.json -H "$AH" "https://console.vast.ai/api/v0/bundles/?q=$Q"
  OID=$(python3 -c "import json;bad=set('$BAD'.split());o=[x for x in json.load(open('/tmp/r8off.json'))['offers'] if str(x['id']) not in bad];print(o[0]['id'])")
  log "attempt $attempt renting $(python3 -c "import json;x=[x for x in json.load(open('/tmp/r8off.json'))['offers'] if x['id']==$OID][0];print(x['gpu_name'],x['id'],'%.2f/h'%x['dph_total'],x.get('geolocation'))")"
  curl -s -o /dev/null -X PUT -H "$AH" -H "Content-Type: application/json" https://console.vast.ai/api/v0/asks/$OID/ -d '{"client_id":"me","image":"pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime","disk":80,"runtype":"ssh_direc ssh_proxy","onstart":"mkdir -p /workspace/t","label":"nko-r8"}'
  sleep 5; curl -s -o /tmp/r8i.json -H "$AH" https://console.vast.ai/api/v0/instances/; CID=$(python3 -c "import json;d=json.load(open('/tmp/r8i.json'));print([i['id'] for i in d['instances'] if i.get('label')=='nko-r8'][-1])"); echo $CID > .r8_contract; log "contract $CID"
  st=""; for i in $(seq 1 40); do curl -s -o /tmp/r8s.json -H "$AH" https://console.vast.ai/api/v0/instances/$CID/; st=$(python3 -c "
import json;d=json.load(open('/tmp/r8s.json'));i=d.get('instances',d);i=i[0] if isinstance(i,list) else i
print(i.get('actual_status'), i.get('ssh_host'), i.get('ssh_port'), (i.get('status_msg') or '')[:60].replace(' ','_'))" 2>/dev/null); echo "$st" | grep -q "^running" && break; echo "$st" | grep -qi "error" && break; sleep 15; done
  IP=$(echo "$st" | awk '{print $2}'); P=$(echo "$st" | awk '{print $3}'); echo "$IP $P" > .box_r8; sleep 30; ssh-keygen -R "[$IP]:$P" >/dev/null 2>&1
  if echo "$st" | grep -q "^running" && timeout 40 ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -i ~/.ssh/id_vastai -p $P root@$IP 'echo SSH_OK' 2>/dev/null | grep -q SSH_OK; then OK=1; log "box $IP $P up"; break; fi
  log "box $CID unusable ($st), destroying and trying another offer"; curl -s -o /dev/null -X DELETE -H "$AH" https://console.vast.ai/api/v0/instances/$CID/; BAD="$BAD $OID"
done
[ $OK = 1 ] || { log "FAILED: no usable box after 4 attempts"; echo R8_ORCH_DONE; exit 1; }
bx() { ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25 -o ServerAliveInterval=15 -i ~/.ssh/id_vastai -p $P root@$IP "$@" 2>&1 | grep -v -e Welcome -e 'Have fun'; }
RS="ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -i $HOME/.ssh/id_vastai -p $P"
for k in 1 2 3; do bx 'mkdir -p /workspace/t/tt /workspace/t/logs /workspace/t/repo-next; pip install -q transformers==4.57.6 huggingface_hub==0.36.2 scipy==1.17.1 soundfile==0.14.0 tokenizers==0.22.2 pyarrow praat-parselmouth 2>&1 | grep -v -i warning | tail -1; HF_HUB_DISABLE_TELEMETRY=1 python -c "
from transformers import Wav2Vec2BertModel, SeamlessM4TFeatureExtractor
SeamlessM4TFeatureExtractor.from_pretrained(\"facebook/w2v-bert-2.0\"); Wav2Vec2BertModel.from_pretrained(\"facebook/w2v-bert-2.0\"); print(\"W2V_OK\")" 2>&1 | tail -1' | grep -q W2V_OK && { DEPS=1; break; }; sleep 20; done; [ "${DEPS:-0}" = 1 ] || { log "FAILED: deps on box"; echo R8_ORCH_DONE; exit 1; }; log "deps ok"
cd $W && rsync -a -e "$RS" repo-next/tone repo-next/labels root@$IP:/workspace/t/repo-next/ >/dev/null 2>&1
rsync -a --bwlimit=1800 -e "$RS" tone-data/tagger.pt train-toned/af_labels.jsonl train-toned/run_r8.sh train-toned/PREREG-r8.md root@$IP:/workspace/t/tt/ >/dev/null 2>&1
bx 'cd /workspace/t/tt; nohup env HF_HUB_DISABLE_TELEMETRY=1 PYTHONWARNINGS=ignore python ../repo-next/tone/teacher/train_toned.py prep-anchor --labels af_labels.jsonl --shards 10 --test 1000 --out anchor > ../logs/prep_anchor.log 2>&1 < /dev/null &' >/dev/null
rsync -a --bwlimit=1800 -e "$RS" train-toned/r4 train-toned/r5/phrases root@$IP:/workspace/t/tt/ >/dev/null 2>&1
rsync -a --bwlimit=1800 -e "$RS" train-toned/r8/phrases8 root@$IP:/workspace/t/tt/ >/dev/null 2>&1
rsync -a --bwlimit=1800 -e "$RS" up-v2/r5/tone_r5_E_step4000.pt up-v2/h100/toned_r2_step6000.pt root@$IP:/workspace/t/tt/ >/dev/null 2>&1
log "staged: $(bx 'cd /workspace/t/tt; sha256sum tone_r5_E_step4000.pt toned_r2_step6000.pt | cut -c1-12 | tr "\n" " "; ls phrases8/clips | wc -l; tail -1 ../logs/prep_anchor.log' | tr '\n' ' ')"
bx 'cd /workspace/t/tt; nohup bash run_r8.sh > ../logs/r8_chain.log 2>&1 < /dev/null &' >/dev/null; bx 'pgrep -f "[r]un_r8.sh" >/dev/null && echo CHAIN_UP' | grep -q CHAIN_UP || { log "FAILED: chain did not start"; echo R8_ORCH_DONE; exit 1; }; log "chain started"
until bx 'grep -qE "R8 done|FAILED" /workspace/t/logs/r8_chain.log && echo FIN' | grep -q FIN; do sleep 300; done
log "chain: $(bx 'cat /workspace/t/logs/r8_chain.log' | tr '\n' ' ' | cut -c1-1500)"
mkdir -p $T/eval-r8 $W/up-v2/r8; rsync -a -e "$RS" root@$IP:/workspace/t/tt/eval/ root@$IP:/workspace/t/logs/train_I.log root@$IP:/workspace/t/logs/align8.log $T/eval-r8/ >/dev/null 2>&1
rsync -a -e "$RS" root@$IP:/workspace/t/tt/phrases8/index.jsonl $T/eval-r8/phrases8_index_aligned.jsonl >/dev/null 2>&1
rsync -a --partial -e "$RS" root@$IP:/workspace/t/tt/run_I/step_4000.pt $W/up-v2/r8/tone_r8_I_step4000.pt >/dev/null 2>&1
x=$(bx 'sha256sum /workspace/t/tt/run_I/step_4000.pt | cut -c1-16' | tail -1); y=$(shasum -a 256 $W/up-v2/r8/tone_r8_I_step4000.pt 2>/dev/null | cut -c1-16)
log "I ckpt box=$x mac4=$y"
if [ -n "$x" ] && [ "$x" = "$y" ]; then curl -s -o /dev/null -X DELETE -H "$AH" https://console.vast.ai/api/v0/instances/$CID/; log "box $CID destroyed"; else log "SHA MISMATCH, box kept"; fi
echo R8_ORCH_DONE
