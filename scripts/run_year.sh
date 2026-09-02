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

RECIPE_ENV="${RECIPE_ENV:-scripts/recipe_v3.env}"
if [[ ! -f "$RECIPE_ENV" ]]; then
  printf 'recipe environment file does not exist: %s\n' "$RECIPE_ENV" >&2
  exit 2
fi
if ! source "$RECIPE_ENV"; then
  printf 'failed to source recipe environment file: %s\n' "$RECIPE_ENV" >&2
  exit 2
fi
if [[ -z "${RECIPE:-}" || -z "${RUN_FLAGS:-}" || -z "${RUN_SUFFIX:-}" || \
      -z "${PER_CLASS:-}" || -z "${MAPSTRAT_PER_CLASS:-}" ]]; then
  printf 'recipe environment file is missing required values: %s\n' "$RECIPE_ENV" >&2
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

tag_run_recipe() {
  local log="$1"
  local run_dir="$2"

  run_cmd "$log" uv run python -c \
    'import json, sys; from pathlib import Path; path = Path(sys.argv[1]); data = json.loads(path.read_text(encoding="utf-8")); data["recipe"] = sys.argv[2]; path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")' \
    "$run_dir/run_labels.json" "$RECIPE"
}

copy_artifact() {
  local log="$1"
  local source="$2"
  local destination="$3"

  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY: cp %q %q\n' "$source" "$destination"
    return 0
  fi

  cp "$source" "$destination" >> "$log" 2>&1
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
  run_name="${uf}-${START_YEAR}-${END_YEAR}${RUN_SUFFIX}"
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
  run_created=""
  if [[ -f "$mosaic" ]]; then
    skip_artifact "$mosaic"
  elif ! run_cmd "$log" uv run agro-predictor run \
    --preset full --state "$UF" --start "$START" --end "$END" \
    --no-labels --samples-csv "$train" --local-data \
    $RUN_FLAGS --name "$run_name"; then
    note "$UF" run FAIL
    record_summary "$UF" run FAIL
    continue
  else
    run_created=1
  fi
  if [[ -n "$run_created" ]] && ! tag_run_recipe "$log" "$run_dir"; then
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

  accuracy="${run_dir}/validation/accuracy.json"
  accuracy_balanced="${run_dir}/validation/accuracy_balanced.json"
  accuracy_mapstrat="${run_dir}/validation/accuracy_mapstrat.json"
  mapstrat_points="data/labels/mapstrat_$(basename "$run_dir").csv"

  if [[ -f "$accuracy_mapstrat" ]]; then
    skip_artifact "$accuracy_mapstrat"
    note "$UF" validate OK
    note "$UF" mapstrat OK
  elif ! run_cmd "$log" uv run agro-predictor validate-map \
    --dir "$run_dir" --points "$holdout" --state "$UF"; then
    note "$UF" validate FAIL
    [[ "$DRY_RUN" == 1 ]] || printf '%s validate FAIL\n' "$UF" >> "$log"
  elif ! copy_artifact "$log" "$accuracy" "$accuracy_balanced"; then
    note "$UF" validate FAIL
    [[ "$DRY_RUN" == 1 ]] || printf '%s validate FAIL\n' "$UF" >> "$log"
  else
    note "$UF" validate OK
    if ! run_cmd "$log" uv run python scripts/make_map_holdout.py \
      --run "$(basename "$run_dir")" --state "$UF" --train-csv "$train" \
      --per-class "$MAPSTRAT_PER_CLASS"; then
      note "$UF" mapstrat FAIL
      [[ "$DRY_RUN" == 1 ]] || printf '%s mapstrat FAIL\n' "$UF" >> "$log"
    elif ! run_cmd "$log" uv run agro-predictor validate-map \
      --dir "$run_dir" --points "$mapstrat_points" --state "$UF"; then
      note "$UF" mapstrat FAIL
      [[ "$DRY_RUN" == 1 ]] || printf '%s mapstrat FAIL\n' "$UF" >> "$log"
    elif ! copy_artifact "$log" "$accuracy" "$accuracy_mapstrat"; then
      note "$UF" mapstrat FAIL
      [[ "$DRY_RUN" == 1 ]] || printf '%s mapstrat FAIL\n' "$UF" >> "$log"
    else
      note "$UF" mapstrat OK
    fi
  fi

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
