#!/bin/bash
# Fetch artifacts listed in artifacts/manifest.json and verify sha256 + size. Nothing is used unverified.
#   scripts/fetch-artifacts.sh [name ...]      (default: all)    DEST=<dir> (default: .artifacts)
# Manifest entry: {"name","kind","gs","sha256","bytes","producer_commit","producer_machine","source","created_at"}
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DEST=${DEST:-.artifacts}
python3 - "$DEST" "$@" <<'PY'
import hashlib, json, os, subprocess, sys
dest, want = sys.argv[1], set(sys.argv[2:])
m = json.load(open("artifacts/manifest.json"))
bad = 0
for a in m["artifacts"]:
    if want and a["name"] not in want:
        continue
    out = os.path.join(dest, a["kind"], a["name"], os.path.basename(a["gs"]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    def ok():
        if not os.path.exists(out) or os.path.getsize(out) != a["bytes"]:
            return False
        h = hashlib.sha256()
        with open(out, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest() == a["sha256"]
    if not ok():
        # Stream with `storage cat` and rename only after our own sha256 check: on Mac1 (gcloud 550)
        # `storage cp` downloads every byte, then hangs for hours finalizing the .gstmp file.
        with open(out + ".part", "wb") as f:
            subprocess.run(["gcloud", "storage", "cat", a["gs"]], stdout=f, check=True)
        os.replace(out + ".part", out)
    if ok():
        print(f"ok  {a['name']}  {out}")
    else:
        print(f"BAD {a['name']}: sha256/size mismatch, removing {out}", file=sys.stderr)
        os.remove(out); bad += 1
sys.exit(1 if bad else 0)
PY
