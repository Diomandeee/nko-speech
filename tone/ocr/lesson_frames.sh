#!/bin/bash
# One Baba lesson -> de-duplicated frames for tone/ocr/ocr.py frames (R1-c follow-up, docs/PLAN.md).
# Pulls gdrive:NKo-Baba/raw/<id>/<id>.mp4, checks sha256 and size against the lane receipt, keeps one frame per
# 10 s minus near-duplicates (slides are static), then deletes the local video: only frames stay on disk.
#   tone/ocr/lesson_frames.sh <video_id> <out_dir>        (frames land in <out_dir>/<video_id>/f_NNNN.png)
#   tone/ocr/lesson_frames.sh <video_id> <out_dir> --times <audio_dir>
#       for frames already extracted: reruns the same filter (images to a temp dir only) and records each kept frame's
#       time in <out_dir>/<video_id>/times.json (f_NNNN -> seconds; a slide is on screen until the next frame's time),
#       checks every frame of the pass against the existing PNGs, and copies the audio stream
#       unchanged to <audio_dir>/<video_id>.mka (the slide times and the audio share one clock).
#       A lesson with no PNGs yet (first pass, e.g. lane baba-raw-v2) keeps this pass's frames, so one run gives frames,
#       times and audio together.
set -euo pipefail
id=$1; out=$2/$id; tmp=$2/.video-$id; mode=${3:-}; adir=${4:-}
FILTER="fps=1/10,mpdecimate=hi=64*12:lo=64*5:frac=0.33"
mkdir -p "$out" "$tmp"
rclone copy "gdrive:NKo-Baba/raw/$id/" "$tmp" --include "$id.mp4" --include receipt.json 2>/dev/null
python3 - "$tmp" "$id" <<'PY'
import hashlib, json, os, sys
d, i = sys.argv[1:]; r = json.load(open(f'{d}/receipt.json')); p = f'{d}/{i}.mp4'; h = hashlib.sha256()
with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
if h.hexdigest() != r['sha256'] or os.path.getsize(p) != r['bytes']: sys.exit(f'{i}: sha256/size differ from receipt')
PY
if [ "$mode" != --times ]; then
    ffmpeg -nostdin -loglevel error -i "$tmp/$id.mp4" -vf "$FILTER" -fps_mode vfr "$out/f_%04d.png"
    rm -rf "$tmp"
    echo "$id $(ls "$out" | wc -l | tr -d ' ') frames"
    exit 0
fi
[ -n "$adir" ] || { echo "usage: $0 <id> <out_dir> --times <audio_dir>" >&2; exit 2; }
mkdir -p "$adir"
mkdir -p "$tmp/g"
ffmpeg -nostdin -hide_banner -i "$tmp/$id.mp4" -vf "$FILTER,showinfo" -fps_mode vfr "$tmp/g/f_%04d.png" 2> "$tmp/showinfo.txt"
ffmpeg -nostdin -loglevel error -y -i "$tmp/$id.mp4" -vn -c:a copy "$adir/$id.mka"
ls "$out"/f_*.png >/dev/null 2>&1 || cp "$tmp"/g/f_*.png "$out"/
python3 - "$tmp" "$out" "$id" "$adir/$id.mka" <<'PY'
import hashlib, json, os, re, subprocess, sys
import numpy as np
from PIL import Image
tmp, out, i, ogg = sys.argv[1:]
times = [float(m) for m in re.findall(r'\] n:\s*\d+ pts:\s*-?\d+ pts_time:([0-9.]+)', open(f'{tmp}/showinfo.txt').read())]
pngs = sorted(f for f in os.listdir(out) if re.fullmatch(r'f_\d{4}\.png', f))
if len(times) != len(pngs): sys.exit(f'{i}: {len(times)} frames from the filter, {len(pngs)} PNGs on disk')
diffs = []  # every frame of this pass against the PNG already on disk (same filter, so the same images)
for f in pngs:
    a = np.asarray(Image.open(f'{tmp}/g/{f}').convert('RGB'), dtype=np.int16)
    b = np.asarray(Image.open(f'{out}/{f}').convert('RGB'), dtype=np.int16)
    diffs.append(round(float(np.abs(a - b).mean()), 2) if a.shape == b.shape else None)
if any(d is None or d > 1 for d in diffs): sys.exit(f'{i}: frames differ from the PNGs (max mean abs diff {max(d if d is not None else 999 for d in diffs)})')
dur = float(json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', ogg],
                                      capture_output=True, check=True).stdout)['format']['duration'])
h = hashlib.sha256(open(ogg, 'rb').read()).hexdigest()
json.dump({'video_id': i, 'filter': 'fps=1/10,mpdecimate=hi=64*12:lo=64*5:frac=0.33', 'frames': dict(zip(pngs, times)),
           'max_mean_abs_diff': max(diffs), 'audio': {'file': os.path.basename(ogg), 'sha256': h, 'bytes': os.path.getsize(ogg),
           'duration_s': dur}}, open(f'{out}/times.json', 'w'), indent=1)
print(f'{i} {len(pngs)} frames timed, audio {dur:.0f} s, max frame diff {max(diffs)}')
PY
rm -rf "$tmp"
