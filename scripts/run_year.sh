#!/usr/bin/env bash
# Run the national classification pipeline for one complete crop year.
#
# Idempotent: artifact-producing stages are skipped when their output already
# exists, prefetch resumes partial downloads, and logs/status are append-only.
# A failing stage records FAIL and moves on to the next state.
#
# Keep the bash shebang: this guarantees bash execution after an equivalent
# state loop in this repository was accidentally run under zsh and broke.
set -uo pipefail

if [[ -z "${CAFFEINATED:-}" && "$(uname)" == Darwin ]] && command -v caffeinate >/dev/null; then
  CAFFEINATED=1 exec caffeinate -i -s "$0" "$@"
fi

cd "$(dirname "$0")/.."

usage() {
  printf 'Usage: %s <crop_year_end>\n' "$0" >&2
}

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  usage
  exit 2
fi

END_YEAR=$((10#$1))
if (( END_YEAR < 2 )); then
  usage
  exit 2
fi

# Sep DOY 257 falls on Sep 13 in leap years and Sep 14 otherwise. Apply the
# Gregorian century exception explicitly so historical and future sweeps agree.
crop_year_start() {
  local year="$1"
  local day=14

  if (( year % 400 == 0 || (year % 4 == 0 && year % 100 != 0) )); then
    day=13
  fi

  printf '%04d-09-%02d\n' "$year" "$day"
}

START_YEAR=$((END_YEAR - 1))
START="$(crop_year_start "$START_YEAR")"
printf -v END '%04d-08-31' "$END_YEAR"

STATES="${STATES:-AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO}"
ONLY="${ONLY:-}"
DRY_RUN="${DRY_RUN:-0}"

BASE="output/year-sweep/$END_YEAR"
STATUS="$BASE/status.tsv"

if [[ "$DRY_RUN" != 1 ]]; then
  mkdir -p "$BASE/logs"
  [[ -f "$STATUS" ]] || printf 'state\tstage\tresult\ttimestamp\n' > "$STATUS"
fi

note() {
  local uf="$1"
  local stage="$2"
  local result="$3"

  [[ "$DRY_RUN" == 1 ]] && return 0
  printf "%s\t%s\t%s\t%s\n" "$uf" "$stage" "$result" "$(date '+%F %T')" >> "$STATUS"
}

run_cmd() {
  local log="$1"
  shift

  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY:'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi

  "$@" >> "$log" 2>&1
}

skip_artifact() {
  printf 'skip: %s exists\n' "$1"
}

STATE_LIST=()
ONLY_LIST=()
read -r -a STATE_LIST <<< "$STATES"
if [[ -n "$ONLY" ]]; then
  read -r -a ONLY_LIST <<< "$ONLY"
fi

state_selected() {
  local state="$1"
  local wanted

  (( ${#ONLY_LIST[@]} == 0 )) && return 0
  for wanted in "${ONLY_LIST[@]}"; do
    [[ "$state" == "$wanted" ]] && return 0
  done
  return 1
}

SUMMARY_STATES=()
SUMMARY_STAGES=()
SUMMARY_RESULTS=()
OVERALL_STATUS=0

record_summary() {
  local state="$1"
  local stage="$2"
  local result="$3"

  SUMMARY_STATES+=("$state")
  SUMMARY_STAGES+=("$stage")
  SUMMARY_RESULTS+=("$result")
  if [[ "$result" == FAIL ]]; then
    OVERALL_STATUS=1
  fi
}

for UF in "${STATE_LIST[@]}"; do
  state_selected "$UF" || continue

  uf="$(printf '%s' "$UF" | tr '[:upper:]' '[:lower:]')"
  samples="data/labels/mapbiomas_${uf}_${START}_${END}.csv"
  train="data/labels/mapbiomas_${uf}_${START}_${END}_train.csv"
  holdout="data/labels/mapbiomas_${uf}_${START}_${END}_holdout.csv"
  run_name="${uf}-${START_YEAR}-${END_YEAR}"
  run_dir="output/$run_name"
  mosaic="$run_dir/${run_name}_class_mosaic.tif"
  areas="$run_dir/areas.json"
  roi="data/roi/${uf}_boundary.geojson"
  log="$BASE/logs/${uf}.log"

  # Keep both split paths explicit: classification consumes train, while holdout
  # is the sibling artifact produced by make-samples for later validation work.
  : "$holdout"

  printf '=== %s start=%s end=%s %s ===\n' "$UF" "$START" "$END" "$(date '+%F %T')"

  if [[ -f "$roi" ]]; then
    skip_artifact "$roi"
  elif ! run_cmd "$log" uv run agro-predictor fetch-roi --state "$UF"; then
    note "$UF" roi FAIL
    record_summary "$UF" roi FAIL
    continue
  fi
  note "$UF" roi OK

  if [[ -f "$samples" ]]; then
    skip_artifact "$samples"
  elif ! run_cmd "$log" uv run agro-predictor make-samples \
    --state "$UF" --start "$START" --end "$END"; then
    note "$UF" samples FAIL
    record_summary "$UF" samples FAIL
    continue
  fi
  note "$UF" samples OK

  # Prefetch has no cheap completion artifact. It resumes partial downloads, so
  # retry the whole command through transient BDC 500 bursts.
  prefetched=""
  for attempt in 1 2 3 4 5 6 7 8; do
    if run_cmd "$log" uv run agro-predictor prefetch \
      --preset full --state "$UF" --start "$START" --end "$END"; then
      prefetched=1
      break
    fi

    if (( attempt < 8 )); then
      printf 'prefetch attempt %d failed; retrying in 300 seconds\n' "$attempt" >> "$log"
      sleep 300
    fi
  done
  if [[ -z "$prefetched" ]]; then
    note "$UF" prefetch FAIL
    record_summary "$UF" prefetch FAIL
    continue
  fi
  note "$UF" prefetch OK

  # The class mosaic, rather than an intermediate run file, proves that the
  # state classification reached its required output.
  if [[ -f "$mosaic" ]]; then
    skip_artifact "$mosaic"
  elif ! run_cmd "$log" uv run agro-predictor run \
    --preset full --state "$UF" --start "$START" --end "$END" \
    --no-labels --samples-csv "$train" --local-data; then
    note "$UF" run FAIL
    record_summary "$UF" run FAIL
    continue
  fi
  note "$UF" run OK

  if [[ -f "$areas" ]]; then
    skip_artifact "$areas"
  elif ! run_cmd "$log" uv run agro-predictor areas --dir "$run_dir" --state "$UF"; then
    note "$UF" areas FAIL
    record_summary "$UF" areas FAIL
    continue
  fi
  note "$UF" areas OK

  note "$UF" done OK
  record_summary "$UF" areas OK
  printf '=== %s done %s ===\n' "$UF" "$(date '+%F %T')"
done

printf '\nstate\tfinal_stage\tresult\n'
for ((i = 0; i < ${#SUMMARY_STATES[@]}; i++)); do
  printf '%s\t%s\t%s\n' \
    "${SUMMARY_STATES[$i]}" "${SUMMARY_STAGES[$i]}" "${SUMMARY_RESULTS[$i]}"
done

printf '=== SWEEP COMPLETE %s ===\n' "$(date '+%F %T')"
exit "$OVERALL_STATUS"
