#!/usr/bin/env bash
# One-shot repair for AM years whose tile 011008 was labeled from a
# mid-write-truncated bayes file (see smooth_from_existing_probs.py
# MIN_VALID_PIXEL_RATIO). Re-heals each run dir, rebuilds its clipped
# mosaic, refreshes areas, and rebuilds that year's national mosaic.
set -uo pipefail

if [[ -z "${CAFFEINATED:-}" && "$(uname)" == Darwin ]] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i -s "$0" "$@"
fi

cd "$(dirname "$0")/../.."

for END in "$@"; do
  d="output/am-$((END - 1))-$END"
  echo "=== repair $d $(date '+%H:%M') ==="
  uv run python scripts/smooth_from_existing_probs.py "$d" --multicores 4 \
    || { echo "$END recovery FAIL"; continue; }
  rm -f "$d"/*_class_mosaic*.tif
  uv run agro-predictor areas --dir "$d" --state AM > /dev/null \
    || { echo "$END areas FAIL"; continue; }
  uv run python scripts/build_national_mosaic.py "$END" > /dev/null \
    || { echo "$END mosaic FAIL"; continue; }
  echo "$END REPAIRED"
done
echo "REPAIR DONE"
