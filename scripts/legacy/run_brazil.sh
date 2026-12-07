#!/bin/bash
# Classify every Brazilian state for the 2025/26 crop year using the proven
# recipe: era-calibrated MapBiomas samples, prefetched local COG cache
# (streaming stalls on this network), then areas + spatial-holdout scoring.
#
# Idempotent: each stage is skipped when its artifact already exists, so the
# script can be relaunched after any interruption and resumes where it stopped.
# A failing stage records FAIL in status.tsv and moves on to the next state.
set -u
cd "$(dirname "$0")/../.."

START=2025-09-14
END=2026-08-10
# Smallest states first so problems with the loop surface on cheap runs.
# MS is omitted: output/ms-2025-2026-v3 is already the map of record.
STATES="DF SE AL RJ ES RN PB SC PE AP CE AC PR RR RO SP PI TO RS MA GO BA MG MT PA AM"

BASE=output/brazil-2026
STATUS=$BASE/status.tsv
mkdir -p "$BASE/logs"
[ -f "$STATUS" ] || printf "state\tstage\tresult\ttimestamp\n" > "$STATUS"

note() { printf "%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$(date '+%F %T')" >> "$STATUS"; }

for UF in $STATES; do
  uf=$(echo "$UF" | tr '[:upper:]' '[:lower:]')
  run_dir=output/${uf}-2025-2026
  log=$BASE/logs/${uf}.log
  train=data/labels/mapbiomas_${uf}_${START}_${END}_train.csv
  holdout=data/labels/mapbiomas_${uf}_${START}_${END}_holdout.csv

  echo "=== $UF start $(date '+%F %T') ==="

  if [ ! -f "$train" ]; then
    uv run agro-predictor fetch-roi --state "$UF" >> "$log" 2>&1 \
      || { note "$UF" roi FAIL; continue; }
    uv run agro-predictor make-samples --state "$UF" --start "$START" --end "$END" >> "$log" 2>&1 \
      || { note "$UF" samples FAIL; continue; }
  fi
  note "$UF" samples OK

  # prefetch resumes partial downloads, so retrying the whole command is cheap
  prefetched=""
  for attempt in 1 2 3; do
    if uv run agro-predictor prefetch --preset full --state "$UF" --start "$START" --end "$END" >> "$log" 2>&1; then
      prefetched=1
      break
    fi
    sleep 120
  done
  [ -n "$prefetched" ] || { note "$UF" prefetch FAIL; continue; }
  note "$UF" prefetch OK

  if [ ! -f "$run_dir/run_labels.json" ]; then
    uv run agro-predictor run --preset full --state "$UF" --start "$START" --end "$END" \
      --no-labels --samples-csv "$train" --local-data >> "$log" 2>&1 \
      || { note "$UF" run FAIL; continue; }
  fi
  note "$UF" run OK

  if [ ! -f "$run_dir/areas.json" ]; then
    uv run agro-predictor areas --dir "$run_dir" --state "$UF" >> "$log" 2>&1 \
      || note "$UF" areas FAIL
  fi
  if [ ! -f "$run_dir/validation/accuracy.json" ]; then
    uv run agro-predictor validate-map --dir "$run_dir" --points "$holdout" --state "$UF" >> "$log" 2>&1 \
      || note "$UF" validate FAIL
  fi
  note "$UF" done OK
  echo "=== $UF done $(date '+%F %T') ==="
done

echo "=== SWEEP COMPLETE $(date '+%F %T') ==="
awk -F'\t' '$3 == "FAIL"' "$STATUS" | sort -u || true
