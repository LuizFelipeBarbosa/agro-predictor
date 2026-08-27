#!/usr/bin/env bash
# Run every outstanding crop-year sweep, repair Amazonas, build the national
# mosaic, and release the raw MODIS cache before starting the next crop year.
set -uo pipefail

cd "$(dirname "$0")/.."

DRY_RUN="${DRY_RUN:-0}"
SWEEP_ATTEMPTS="${SWEEP_ATTEMPTS:-3}"
SUMMARY="output/year-sweep/all_years_driver.tsv"
OVERALL_STATUS=0

if [[ ! "$SWEEP_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'SWEEP_ATTEMPTS must be a positive integer, got: %s\n' "$SWEEP_ATTEMPTS" >&2
  exit 2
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

count_areas_ok() {
  local status="$1"

  if [[ ! -f "$status" ]]; then
    printf '0\n'
    return 0
  fi

  awk -F '\t' '
    $2 == "areas" && $3 == "OK" { states[$1] = 1 }
    END { print length(states) }
  ' "$status"
}

append_summary() {
  local year="$1"
  local swept_count="$2"
  local am="$3"
  local mosaic="$4"
  local timestamp
  timestamp="$(date '+%F %T')"

  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY: summary row: %s\t%s\t%s\t%s\t%s\n' \
      "$year" "$swept_count" "$am" "$mosaic" "$timestamp"
    return 0
  fi

  printf '%s\t%s\t%s\t%s\t%s\n' \
    "$year" "$swept_count" "$am" "$mosaic" "$timestamp" >> "$SUMMARY"
}

if [[ "$DRY_RUN" != 1 ]]; then
  mkdir -p "$(dirname "$SUMMARY")"
  [[ -f "$SUMMARY" ]] || \
    printf 'year\tswept_count\tam\tmosaic\ttimestamp\n' > "$SUMMARY"
fi

for END_YEAR in $(seq "${FROM:-2007}" "${TO:-2025}"); do
  BASE="output/year-sweep/$END_YEAR"
  STATUS="$BASE/status.tsv"
  NATIONAL_MOSAIC="$BASE/brazil_class_mosaic_$END_YEAR.tif"

  # Step 1: an existing national artifact means the whole year is complete.
  if [[ -f "$NATIONAL_MOSAIC" ]]; then
    printf 'skip year %s: %s exists\n' "$END_YEAR" "$NATIONAL_MOSAIC"
    continue
  fi

  printf '=== YEAR %s ===\n' "$END_YEAR"

  # Step 2: run the state sweep until all non-AM states have areas artifacts.
  AREAS_OK="$(count_areas_ok "$STATUS")"
  for ((attempt = 1; attempt <= SWEEP_ATTEMPTS; attempt++)); do
    printf 'sweep year %s: attempt %d/%d\n' \
      "$END_YEAR" "$attempt" "$SWEEP_ATTEMPTS"
    run_cmd env DRY_RUN="$DRY_RUN" scripts/run_year.sh "$END_YEAR"
    SWEEP_EXIT=$?

    # Count unique states after every attempt. status.tsv is append-only, so a
    # retry can leave duplicate "areas OK" rows for already-completed states.
    AREAS_OK="$(count_areas_ok "$STATUS")"
    if [[ "$DRY_RUN" == 1 ]]; then
      printf 'DRY: existing status has %s unique areas-OK states; simulated attempt did not change it\n' \
        "$AREAS_OK"
    else
      printf 'sweep year %s: attempt %d exit=%d, unique areas-OK states=%s/26\n' \
        "$END_YEAR" "$attempt" "$SWEEP_EXIT" "$AREAS_OK"
    fi

    # run_year.sh returns nonzero whenever ANY state failed. AM's "run" stage
    # is EXPECTED to fail because of a known sits package issue specific to
    # Amazonas, so that exit code alone neither triggers nor prevents a retry.
    # The other 26 states reaching "areas OK" is the sweep success condition;
    # AM is deliberately healed separately below.
    if (( AREAS_OK >= 26 )); then
      break
    fi

    if (( attempt < SWEEP_ATTEMPTS )); then
      if [[ "$DRY_RUN" == 1 ]]; then
        printf 'DRY: threshold not proven; retry would sleep 300 seconds\n'
      fi
      run_cmd sleep 300
    fi
  done

  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY: sweep completion cannot be proven without running it; continuing through the planned year steps\n'
  elif (( AREAS_OK < 26 )); then
    printf 'FAIL year %s: sweep reached only %s/26 unique areas-OK states after %s attempts\n' \
      "$END_YEAR" "$AREAS_OK" "$SWEEP_ATTEMPTS" >&2
    append_summary "$END_YEAR" "$AREAS_OK" NOT_REACHED NOT_REACHED
    OVERALL_STATUS=1
    continue
  fi

  # Step 3: recover AM independently from its existing probability rasters.
  AM_DIR="output/am-$((END_YEAR - 1))-$END_YEAR"
  AM_AREAS="$AM_DIR/areas.json"
  AM_RESULT=FAIL
  AM_HEALED=0

  if [[ -f "$AM_AREAS" ]]; then
    printf 'skip: %s exists; AM is already healed\n' "$AM_AREAS"
    AM_RESULT=OK
    AM_HEALED=1
  elif [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY: %s is missing; AM heal would run\n' "$AM_AREAS"
    run_cmd uv run python scripts/smooth_from_existing_probs.py "$AM_DIR"
    # MANDATORY: agro-predictor areas defaults to --state MS; it does not infer
    # the state from an AM run directory. Omitting --state AM silently uses the
    # wrong boundary/config instead of failing, so always pass it explicitly.
    run_cmd uv run agro-predictor areas --dir "$AM_DIR" --state AM
    printf 'DRY: assuming the planned AM heal succeeds for purge and summary simulation\n'
    AM_RESULT=OK
    AM_HEALED=1
  else
    AM_COMMANDS_OK=1
    if ! run_cmd uv run python scripts/smooth_from_existing_probs.py "$AM_DIR"; then
      AM_COMMANDS_OK=0
    else
      # MANDATORY: agro-predictor areas defaults to --state MS; it does not infer
      # the state from an AM run directory. Omitting --state AM silently uses the
      # wrong boundary/config instead of failing, so always pass it explicitly.
      if ! run_cmd uv run agro-predictor areas --dir "$AM_DIR" --state AM; then
        AM_COMMANDS_OK=0
      fi
    fi

    # File presence is authoritative for cache retention: without areas.json,
    # a later manual AM heal still needs the raw tiles retained below.
    if [[ -f "$AM_AREAS" ]]; then
      AM_HEALED=1
    fi
    if (( AM_COMMANDS_OK == 1 && AM_HEALED == 1 )); then
      AM_RESULT=OK
    else
      printf 'WARNING year %s: AM healing failed; building the mosaic without it if necessary\n' \
        "$END_YEAR" >&2
    fi
  fi

  # Step 4: build in the script's default output/year-sweep/<year> directory.
  SKIPPED_STATES=none
  MOSAIC_RESULT=OK
  if [[ "$DRY_RUN" == 1 ]]; then
    run_cmd uv run python scripts/build_national_mosaic.py "$END_YEAR"
    printf 'DRY: mosaic skipped-state output is unavailable; assuming none for the planned summary\n'
  else
    MOSAIC_OUTPUT="$(uv run python scripts/build_national_mosaic.py "$END_YEAR")"
    MOSAIC_EXIT=$?
    [[ -n "$MOSAIC_OUTPUT" ]] && printf '%s\n' "$MOSAIC_OUTPUT"

    if (( MOSAIC_EXIT != 0 )); then
      printf 'FAIL year %s: national mosaic command exited %d\n' \
        "$END_YEAR" "$MOSAIC_EXIT" >&2
      SKIPPED_STATES=build-failed
      MOSAIC_RESULT="SKIPPED:$SKIPPED_STATES"
    else
      SKIPPED_STATES="$(
        printf '%s\n' "$MOSAIC_OUTPUT" |
          awk -F ': ' '/^Skipped states: / { value = $2 } END { print value }'
      )"
      SKIPPED_STATES="${SKIPPED_STATES//[[:space:]]/}"
      if [[ -z "$SKIPPED_STATES" ]]; then
        printf 'WARNING year %s: mosaic output did not report skipped states\n' \
          "$END_YEAR" >&2
        SKIPPED_STATES=unknown
        MOSAIC_RESULT="SKIPPED:$SKIPPED_STATES"
      elif [[ "$SKIPPED_STATES" != none ]]; then
        printf 'WARNING year %s: national mosaic skipped states: %s\n' \
          "$END_YEAR" "$SKIPPED_STATES" >&2
        MOSAIC_RESULT="SKIPPED:$SKIPPED_STATES"
      fi
    fi
  fi

  if [[ "$MOSAIC_RESULT" != OK ]]; then
    OVERALL_STATUS=1
  fi

  # Step 5: purge only this crop year's Sep-Aug raw tiles. If AM was not
  # healed, its six source tiles must remain available for a manual retry.
  if [[ "$DRY_RUN" == 1 ]]; then
    printf "DRY: UV_NO_CACHE=1 END_YEAR=%q AM_HEALED=%q DRY_RUN=1 uv run python - <<'PY' (read-only cache purge scan)\n" \
      "$END_YEAR" "$AM_HEALED"
  fi
  UV_NO_CACHE=1 END_YEAR="$END_YEAR" AM_HEALED="$AM_HEALED" DRY_RUN="$DRY_RUN" \
    uv run python - <<'PY'
import os
import re
from pathlib import Path

cache_dir = Path("data/cache/mod13q1")
filename = re.compile(
    r"TERRA_MODIS_(\d{6})_[A-Za-z]+_(\d{4}-\d{2})-\d{2}\.tif"
)
am_tiles = {"010008", "010009", "011008", "011009", "012008", "012009"}

end_year = int(os.environ["END_YEAR"])
am_healed = os.environ["AM_HEALED"] == "1"
dry_run = os.environ.get("DRY_RUN", "0") == "1"
start = f"{end_year - 1}-09"
end = f"{end_year}-08"

to_delete = []
if cache_dir.is_dir():
    for path in cache_dir.iterdir():
        if not path.is_file():
            continue
        match = filename.fullmatch(path.name)
        if match is None:
            continue
        tile_id, year_month = match.groups()
        if not start <= year_month <= end:
            continue
        if not am_healed and tile_id in am_tiles:
            continue
        to_delete.append(path)

to_delete.sort()
total_bytes = sum(path.stat().st_size for path in to_delete)
if not dry_run:
    for path in to_delete:
        path.unlink()

if dry_run:
    print(
        f"cache purge {end_year}: would delete {len(to_delete)} files and "
        f"free {total_bytes / 1e9:.2f} GB"
    )
else:
    print(
        f"cache purge {end_year}: deleted {len(to_delete)} files and "
        f"freed {total_bytes / 1e9:.2f} GB"
    )
PY
  CACHE_EXIT=$?
  if (( CACHE_EXIT != 0 )); then
    printf 'WARNING year %s: cache purge command exited %d\n' \
      "$END_YEAR" "$CACHE_EXIT" >&2
  fi

  # Step 6: record the result without allowing one year to stop later years.
  append_summary "$END_YEAR" "$AREAS_OK" "$AM_RESULT" "$MOSAIC_RESULT"
done

if [[ -f "$SUMMARY" ]]; then
  cat "$SUMMARY"
elif [[ "$DRY_RUN" == 1 ]]; then
  printf 'DRY: %s does not exist; no persisted summary table to print\n' "$SUMMARY"
fi
printf 'ALL YEARS DRIVER DONE\n'

exit "$OVERALL_STATUS"
