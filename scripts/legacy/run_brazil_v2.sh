#!/bin/bash
# Upgrade the 21 first-pass states to the audit-improved recipe:
# regenerated samples (Bare class, viability floor, guarded split),
# four bands, 200 trees, light Bayesian smoothing (5/10), and the
# in-pipeline urban constraint. The six audit-rebuilt states keep their
# current versions. Idempotent per stage; failures skip to the next state.
set -u
cd "$(dirname "$0")/../.."

START=2025-09-14
END=2026-08-10
BANDS=NDVI,EVI,NIR,MIR
TREES=200
# Smallest first for fast feedback. MS gets -v5 (v2..v4 are earlier experiments).
STATES="DF AL RJ RN PB SC PE AP CE AC PR RO SP PI RS MA GO MS BA MT AM"

BASE=output/brazil-2026-v2
STATUS=$BASE/status.tsv
mkdir -p "$BASE/logs"
[ -f "$STATUS" ] || printf "state\tstage\tresult\ttimestamp\n" > "$STATUS"

note() { printf "%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$(date '+%F %T')" >> "$STATUS"; }
done_stage() { awk -v s="$1" -v g="$2" '$1==s && $2==g && $3=="OK"' "$STATUS" | grep -q .; }

for UF in $STATES; do
  uf=$(echo "$UF" | tr '[:upper:]' '[:lower:]')
  ver=v2; [ "$uf" = ms ] && ver=v5
  name=${uf}-2025-2026-${ver}
  run_dir=output/$name
  log=$BASE/logs/${uf}.log
  prefix=data/labels/mapbiomas_${uf}_${START}_${END}

  echo "=== $UF start $(date '+%F %T') ==="

  # Old-format sample CSVs predate the Bare class and split guards; wipe and
  # regenerate exactly once (recorded in status.tsv).
  if ! done_stage "$UF" samples; then
    rm -f "${prefix}.csv" "${prefix}_train.csv" "${prefix}_holdout.csv" "${prefix}"*.rds
    uv run agro-predictor make-samples --state "$UF" --start "$START" --end "$END" >> "$log" 2>&1 \
      || { note "$UF" samples FAIL; continue; }
    note "$UF" samples OK
  fi

  # prefetch resumes partial downloads, so retrying the whole command is cheap
  prefetched=""
  for attempt in 1 2 3; do
    if uv run agro-predictor prefetch --preset full --state "$UF" --start "$START" --end "$END" \
        --bands "$BANDS" >> "$log" 2>&1; then
      prefetched=1
      break
    fi
    sleep 120
  done
  [ -n "$prefetched" ] || { note "$UF" prefetch FAIL; continue; }
  note "$UF" prefetch OK

  if [ ! -f "$run_dir/run_labels.json" ]; then
    uv run agro-predictor run --preset full --state "$UF" --start "$START" --end "$END" \
      --no-labels --samples-csv "${prefix}_train.csv" \
      --bands "$BANDS" --num-trees "$TREES" \
      --smooth-window-size 5 --smooth-smoothness 10 \
      --local-data --name "$name" >> "$log" 2>&1 \
      || { note "$UF" run FAIL; continue; }
  fi
  note "$UF" run OK

  if [ ! -f "$run_dir/areas.json" ]; then
    uv run agro-predictor areas --dir "$run_dir" --state "$UF" >> "$log" 2>&1 \
      || note "$UF" areas FAIL
  fi
  if [ ! -f "$run_dir/validation/accuracy.json" ]; then
    uv run agro-predictor validate-map --dir "$run_dir" --points "${prefix}_holdout.csv" \
      --state "$UF" >> "$log" 2>&1 \
      || note "$UF" validate FAIL
  fi
  note "$UF" done OK
  echo "=== $UF done $(date '+%F %T') ==="
done

echo "=== V2 SWEEP COMPLETE $(date '+%F %T') ==="
awk -F'\t' '$3 == "FAIL"' "$STATUS" | sort -u || true
