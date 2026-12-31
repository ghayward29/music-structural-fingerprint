#!/usr/bin/env bash
# Assemble the Hugging Face Space bundle into deploy/space/build/.
# Re-run whenever webapp/ or src/stem_features_v2.py changes, then push build/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$HERE/build"

rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/webapp"

# HF Space static files (Space repo root)
cp "$HERE/Dockerfile" "$HERE/README.md" "$HERE/requirements.txt" "$HERE/.dockerignore" "$OUT/"

# App code — preserve the layout server.py expects (src/ next to webapp/)
cp "$REPO/src/stem_features_v2.py" "$OUT/src/"
cp "$REPO/webapp/server.py"        "$OUT/webapp/"
cp -R "$REPO/webapp/model"         "$OUT/webapp/model"
cp -R "$REPO/webapp/static"        "$OUT/webapp/static"

# Never ship scratch
rm -rf "$OUT/webapp/__pycache__" "$OUT/webapp/uploads" "$OUT/webapp/static/__pycache__"

echo "Built HF Space bundle at: $OUT"
echo "Files:"
find "$OUT" -type f | sed "s#$OUT/#  #" | sort
