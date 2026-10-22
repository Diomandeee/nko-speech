#!/bin/bash
# One Baba lesson -> de-duplicated frames for tone/ocr/ocr.py frames (R1-c follow-up, docs/PLAN.md).
# Pulls gdrive:NKo-Baba/raw/<id>/<id>.mp4, checks sha256 and size against the lane receipt, keeps one frame per
# 10 s minus near-duplicates (slides are static), then deletes the local video: only frames stay on disk.
#   tone/ocr/lesson_frames.sh <video_id> <out_dir>        (frames land in <out_dir>/<video_id>/f_NNNN.png)
set -euo pipefail
id=$1; out=$2/$id; tmp=$2/.video-$id
mkdir -p "$out" "$tmp"
rclone copy "gdrive:NKo-Baba/raw/$id/" "$tmp" --include "$id.mp4" --include receipt.json 2>/dev/null
python3 - "$tmp" "$id" <<'PY'
import hashlib, json, os, sys
d, i = sys.argv[1:]; r = json.load(open(f'{d}/receipt.json')); p = f'{d}/{i}.mp4'; h = hashlib.sha256()
with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
if h.hexdigest() != r['sha256'] or os.path.getsize(p) != r['bytes']: sys.exit(f'{i}: sha256/size differ from receipt')
PY
ffmpeg -nostdin -loglevel error -i "$tmp/$id.mp4" -vf "fps=1/10,mpdecimate=hi=64*12:lo=64*5:frac=0.33" \
    -fps_mode vfr "$out/f_%04d.png"
rm -rf "$tmp"
echo "$id $(ls "$out" | wc -l | tr -d ' ') frames"
