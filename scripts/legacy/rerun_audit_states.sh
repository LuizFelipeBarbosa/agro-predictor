#!/usr/bin/env bash
set -euo pipefail

STATES=(es to rr mg pa se)
START=2025-09-14
END=2026-08-10
BANDS=NDVI,EVI,NIR,MIR
NUM_TREES=200
VERSION="${VERSION:-v2}"
OUT_ROOT=output
LOG_DIR=output/audit-rerun-logs

DRY_RUN="${DRY_RUN:-0}"
STAGE="${STAGE:-1}"
END_STAGE="${END_STAGE:-6}"
ONLY="$(printf '%s' "${ONLY:-}" | tr '[:upper:]' '[:lower:]')"

cd "$(dirname "$0")/../.."
mkdir -p "$LOG_DIR"

if [[ ! "$STAGE" =~ ^[1-6]$ ]]; then
  printf 'STAGE must be an integer from 1 through 6 (got %q)\n' "$STAGE" >&2
  exit 2
fi

if [[ ! "$END_STAGE" =~ ^[1-6]$ ]]; then
  printf 'END_STAGE must be an integer from 1 through 6 (got %q)\n' "$END_STAGE" >&2
  exit 2
fi

if [[ -n "$ONLY" ]]; then
  case "$ONLY" in
    es|to|rr|mg|pa|se) ;;
    *)
      printf 'ONLY must be one of: es to rr mg pa se (got %q)\n' "$ONLY" >&2
      exit 2
      ;;
  esac
fi

run_cmd() {
  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY:'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi

  "$@"
}

record_failure() {
  local state="$1"
  local stage="$2"

  printf '%s\tstage %s\n' "$state" "$stage" >> "$LOG_DIR/failures.txt"
  printf '!!! %s failed at stage %s !!!\n' "$state" "$stage" >&2
}

run_checked() {
  local state="$1"
  local stage="$2"
  shift 2

  if run_cmd "$@"; then
    return 0
  fi

  record_failure "$state" "$stage"
  return 1
}

run_state_stages() {
  local uf="$1"
  local UF="$2"
  local label_prefix="data/labels/mapbiomas_${uf}_${START}_${END}"
  local run_dir="${OUT_ROOT}/${uf}-2025-2026-${VERSION}"
  local -a extra_bbox_flags=()

  case "$uf" in
    es)
      extra_bbox_flags=(
        --extra-bbox "-40.5,-18.5,-39.85,-17.9,15" # northern cane belt
        --extra-bbox "-40.5,-18.9,-40.2,-18.3,15"  # NW conilon coffee
      )
      ;;
    to)
      extra_bbox_flags=(
        --extra-bbox "-47.5,-11.3,-46.2,-10.0,15" # Jalapao
        --extra-bbox "-48.3,-9.4,-48.0,-9.0,15"   # Pedro Afonso cane pole
      )
      ;;
    mg)
      extra_bbox_flags=(
        --extra-bbox "-42.6,-17.8,-42.0,-17.3,15" # Jequitinhonha coffee
        --extra-bbox "-46.5,-18.5,-43.5,-15.5,30" # northern plateau Pasture/Cerrado/Wetland boundary zone
      )
      ;;
    rr)
      extra_bbox_flags=(
        --extra-bbox "-61.5,2.5,-59.8,4.6,40" # lavrado savanna (40: Cerrado map PA was starved at 15)
      )
      ;;
    pa)
      extra_bbox_flags=(
        --extra-bbox "-48.7,-4.8,-47.5,-3.0,15" # Paragominas soy corridor
        --extra-bbox "-56.0,1.5,-55.0,2.0,15"   # northern savanna
      )
      ;;
    se)
      extra_bbox_flags=(
        --extra-bbox "-38.2,-10.9,-37.4,-9.8,15" # sertao/caatinga
      )
      ;;
  esac

  # Stage 1: Wipe derived labels so the new class map, viability floor, and split guards apply.
  if (( STAGE <= 1 && 1 <= END_STAGE )); then
    run_checked "$UF" 1 rm -f \
      "${label_prefix}.csv" \
      "${label_prefix}_train.csv" \
      "${label_prefix}_holdout.csv" \
      "${label_prefix}"*.rds || return 1
  fi

  # Stage 2: Rebuild samples and the automatic train/holdout split with targeted extra windows.
  if (( STAGE <= 2 && 2 <= END_STAGE )); then
    run_checked "$UF" 2 uv run agro-predictor make-samples \
      --state "$UF" \
      --start "$START" \
      --end "$END" \
      "${extra_bbox_flags[@]}" || return 1
  fi

  # Stage 3: Prefetch the richer four-band full-preset imagery into the local cache.
  if (( STAGE <= 3 && 3 <= END_STAGE )); then
    run_checked "$UF" 3 uv run agro-predictor prefetch \
      --preset full \
      --state "$UF" \
      --start "$START" \
      --end "$END" \
      --bands "$BANDS" || return 1
  fi

  # Stage 4: Run the cheap point-level holdout gate before committing to full classification.
  if (( STAGE <= 4 && 4 <= END_STAGE )); then
    run_checked "$UF" 4 uv run agro-predictor validate \
      --preset full \
      --state "$UF" \
      --start "$START" \
      --end "$END" \
      --samples-csv "${label_prefix}_train.csv" \
      --holdout-csv "${label_prefix}_holdout.csv" \
      --bands "$BANDS" \
      --num-trees "$NUM_TREES" \
      --local-data || return 1

    printf '>>> %s: check the point-level OA above against the audit baseline before stage 5 (ES .41 TO .41 RR .45 MG .45 PA .49 SE .50)\n' "$UF"
    if [[ "${GATE_PAUSE:-0}" == 1 && "$DRY_RUN" != 1 ]]; then
      if ! read -r -p "Press enter to continue to stage 5 (full run) for ${UF}, or Ctrl-C to abort: "; then
        record_failure "$UF" 4
        return 1
      fi
    fi
  fi

  # Stage 5: Produce the full classification under a new name, preserving the audit-era map.
  if (( STAGE <= 5 && 5 <= END_STAGE )); then
    run_checked "$UF" 5 uv run agro-predictor run \
      --preset full \
      --state "$UF" \
      --start "$START" \
      --end "$END" \
      --no-labels \
      --samples-csv "${label_prefix}_train.csv" \
      --bands "$BANDS" \
      --num-trees "$NUM_TREES" \
      --local-data \
      --name "${uf}-2025-2026-${VERSION}" || return 1
  fi

  # Stage 6: Compute area totals and score the finished map against the spatial holdout.
  if (( STAGE <= 6 && 6 <= END_STAGE )); then
    run_checked "$UF" 6 uv run agro-predictor areas \
      --dir "$run_dir" \
      --state "$UF" || return 1
    run_checked "$UF" 6 uv run agro-predictor validate-map \
      --dir "$run_dir" \
      --points "${label_prefix}_holdout.csv" \
      --state "$UF" || return 1
  fi
}

run_state() {
  local uf="$1"
  local UF
  local status

  UF="$(printf '%s' "$uf" | tr '[:lower:]' '[:upper:]')"
  printf '=== %s start ===\n' "$UF"

  if run_state_stages "$uf" "$UF"; then
    status=0
  else
    status=$?
  fi

  printf '=== %s done ===\n' "$UF"
  return "$status"
}

for uf in "${STATES[@]}"; do
  if [[ -n "$ONLY" && "$uf" != "$ONLY" ]]; then
    continue
  fi

  # Overwrite each state log so it contains exactly that state's latest invocation.
  if run_state "$uf" 2>&1 | tee "$LOG_DIR/${uf}.log"; then
    :
  else
    # run_checked already recorded the state and failed stage; continue the fleet.
    :
  fi
done
