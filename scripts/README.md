# Scripts

Operational drivers, evaluation tools, and environment setup scripts for `agro-predictor`.

## Setup

| Script | Purpose |
|---|---|
| `bootstrap_macos.sh` | Idempotent macOS (Apple Silicon) setup: installs Homebrew R, geospatial libraries, R packages, and `uv sync`. |
| `install_r_packages.R` | Installs `sits`, `arrow`, and `sitsdata` into R. |

## National Classification Drivers

| Script | Purpose |
|---|---|
| `recipe_v4.env` | Default recipe (`RECIPE=v4`, `prior_tau=0.12`, `RUN_SUFFIX="-v4"`, sampling quotas) sourced by `run_year.sh` and `run_all_years.sh`. |
| `recipe_v3.env` | Unprioritized `v3` baseline (`RECIPE=v3`, `RUN_SUFFIX="-v3"`, no class prior); pass via `RECIPE_ENV=scripts/recipe_v3.env`. |
| `run_year.sh` | Idempotent 27-state pipeline driver for one crop year (sample generation → prefetch → classify → areas → holdout → mosaic). |
| `run_all_years.sh` | Multi-year orchestrator wrapping `run_year.sh` across crop years, with cache cleanup between years. |
| `build_national_mosaic.py` | Combines per-state classified rasters into a single national crop-year mosaic and legend JSON. |
| `smooth_from_existing_probs.py` | Recovery helper that smooths and labels multi-tile runs one tile at a time from existing probability cubes. |

## Evaluation & Parameter Sweeps

| Script | Purpose |
|---|---|
| `make_map_holdout.py` | Draws a map-class-stratified MapBiomas reference holdout (`mapstrat_*.csv`) excluding training neighborhoods. |
| `score_ground_truth.py` | Evaluates national model outputs, loss counter, and state holdouts against `benchmarks/*.json` and optional release gates (`benchmarks/scorecard_gates.json`). |
| `sweep_counter_params.py` | Grid-searches timelapse vegetation-loss detector v2 parameters against state-level PRODES series. |
| `sweep_prior_tau.py` | Offline, non-destructive sweep of `--prior-tau` on existing probability cubes against `mapstrat_*.csv`, CONAB, and MapBiomas. |
| `reclassify_with_prior.py` | Materializes `recipe v4` (`prior_tau=0.12`) classified runs across states from existing `*_bayes_*.tif` cubes without retraining. |

## Legacy (`scripts/legacy/`)

Historical one-off or superseded drivers kept for provenance:

- `legacy/run_brazil.sh` — Initial 2025/26 national driver (superseded by `run_year.sh`).
- `legacy/run_brazil_v2.sh` — First v2 upgrade pass for 21 states (superseded by `run_year.sh` + `recipe_v3.env`).
- `legacy/rerun_audit_states.sh` — One-off 6-state audit rebuild (`ES TO RR MG PA SE`).
- `legacy/repair_am_years.sh` — One-off Amazonas tile-011008 repair helper.
