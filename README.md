# agro-predictor

Agricultural land-use classification for all 27 Brazilian states, with
state-level runs and national mosaics, from satellite image time series served
by the
[Brasil Data Cube](https://data.inpe.br/bdc) (BDC / INPE), using the
[sits](https://github.com/e-sensing/sits) methodology through its official
Python API, [pysits](https://github.com/e-sensing/pysits).

Given a crop year (September–August), the pipeline builds a data cube of MODIS
`MOD13Q1-6.1` NDVI/EVI composites (250 m, 16-day, 23 per year), trains a random
forest on labeled time series, classifies every pixel, applies Bayesian
smoothing, and produces a labeled land-use map as cloud-optimized GeoTIFFs,
plus per-class area statistics and accuracy reports.

## Repository layout

| Path | What lives here |
|---|---|
| `src/agro_predictor/` | Core Python package: CLI, `sits` classification pipeline, MapBiomas sampling, postprocessing, area & Olofsson validation, `labeler/` FastAPI backend, and `timelapse/` EVI loss counter |
| `web/` | React + TypeScript + MapLibre SPA for the active-learning web labeler |
| `reports/amazon_atlas/` | Source pipeline and HTML/CSS/JS templates for the interactive **Amazon Frontier Atlas** (builds into `output/amazon-report/site/`) |
| `reports/forest_furrow/` | Reproducible source and builder for the **Forest & Furrow** corrected national report (builds into `output/forest-furrow/site/`) |
| `scripts/` | Active national sweep drivers, mosaic builder, holdout generator, scorecard, and detector sweep (`scripts/legacy/` holds older one-off drivers; see `scripts/README.md`) |
| `benchmarks/` | Official IBGE, CONAB, MapBiomas, and PRODES reference JSONs, release gates (`scorecard_gates.json`), and schema validator |
| `tests/` | Pure-Python test suite (runs without R) |
| `data/` | Tracked labels (`data/labels/labels.csv`, `frozen/`) plus gitignored caches, timelapse grids, and generated label CSVs |
| `output/` | Gitignored run outputs, national mosaics (`year-sweep/`), scorecards (`scorecard/`), timelapse videos, and the built Amazon Frontier Atlas (`amazon-report/site/`) |

## How it works

### The classification pipeline

`agro-predictor run` executes the canonical sits workflow
(`src/agro_predictor/pipeline.py`):

```
BDC STAC ──► data cube ──► random forest ──► per-pixel probs ──► Bayesian ──► labeled map
 (MOD13Q1)   (NDVI/EVI,      trained on        (sits_classify)    smoothing     (sits_label_
              23 dates)    labeled series                        (sits_smooth)  classification)
                                 ▲
                    training samples (three sources, below)
```

1. **Cube** — `sits_cube` assembles a virtual cube of every MOD13Q1 composite
   intersecting the region of interest (ROI) and date window. Nothing is
   downloaded up front; GDAL streams the cloud-optimized GeoTIFFs over HTTP
   during classification (or reads a prefetched local cache, see
   [Local data cache](#local-data-cache-flaky-networks)).
2. **Train** — a random forest (`sits_rfor`) is trained on labeled NDVI/EVI
   time series. Because the model's features are positional (one per
   composite), the cube and training series must share the same 23-step
   crop-year timeline. If the crop year is still in progress and the last
   composites aren't published yet, every training series is trimmed to match
   (down to a minimum of 18 steps); the window start must stay on the day-257
   composite, Sep 13 after a leap year or Sep 14 otherwise, so the calendars
   align.
3. **Classify** — `sits_classify` produces a per-class probability cube.
4. **Smooth** — `sits_smooth` applies Bayesian smoothing, using each pixel's
   neighborhood to remove salt-and-pepper noise.
5. **Label** — `sits_label_classification` takes the argmax, yielding the
   final class map.
6. **Finalize** — the run directory gets a legend (`run_labels.json`), a
   review CSV comparing predictions against user labels, per-class areas, and
   a rendered preview PNG.

### Training samples: three sources

The model is only as good as its training series. Three sources exist, from
quickest to most accurate:

1. **Canned samples** (default) — the public `samples_matogrosso_mod13q1` set
   from the `sitsdata` R package: ~1.8k points, 7 classes (Cerrado, Forest,
   Pasture, and four soy rotations), collected 2006–2016 in Mato Grosso, the
   source state. Good for a working baseline outside its source region; see
   [Known limitations](#known-limitations).
2. **User labels** (`data/labels/labels.csv`) — hand-curated ground-truth
   points you add via the `labels` commands. When present they are merged
   into training automatically and can introduce new classes (e.g.
   Sugarcane). See [Ground truth labels](#ground-truth-labels).
3. **Era-calibrated MapBiomas samples** (`make-samples` + `run
   --samples-csv`) — the recommended path for recent crop years. Terra's
   orbital drift makes recent MODIS years look different from the 2006–2016
   canned signatures, so the model should be trained on series from the era
   being classified. `make-samples` derives training points from [MapBiomas
   Collection 10](https://brasil.mapbiomas.org) (Brazil-wide 30 m annual
   land-cover maps on public cloud storage, read by windowed range-requests —
   no full download):
   - a point qualifies when its MapBiomas class is **stable** (identical in
     2023 and 2024) and **homogeneous** (a full 8×8 block of 30 m pixels —
     one 250 m MODIS footprint — is single-class);
   - random windows are sampled across the state with a per-window quota so
     no single region dominates (classes too concentrated to satisfy it fall
     back with a warning);
   - mosaic/ambiguous MapBiomas classes are excluded on purpose, and classes
     with fewer than 80 usable points or samples from fewer than 3 windows are
     dropped.

   The resulting CSV (longitude, latitude, dates, label) is automatically
   split into spatially disjoint train/holdout sets, and `run --samples-csv
   <train.csv>` then extracts each point's actual MODIS series from the run's
   cube and trains **only** on those (replacing sources 1–2). Extraction is
   the expensive, network-bound step, so results are cached as band-qualified
   `.rds` files next to the CSV.

### Validation: model accuracy vs map accuracy

Two different questions, two different tools:

- **`validate`** — 5-fold cross-validation of the *model* on its own training
  samples (confusion matrix, kappa). This measures how separable the classes
  are, **not** how accurate the map is for the target state.
- **`validate-map`** — samples an already-classified map at independent
  reference points and reports overall accuracy, kappa, and per-class
  producer/user accuracy. For an honest estimate, use the spatially disjoint
  holdout set that `make-samples`/`split-samples` produced and make sure the
  map was trained without those points. The written `accuracy.json` carries a
  caveat: MapBiomas-derived points are weak labels, not field truth.
- **`areas --compare`** — a sanity check at the aggregate level: compares the
  map's per-class area percentages against a published benchmark (SIGA-MS
  land-use tables for MS).

### Module map

| Module (`src/agro_predictor/`) | Role |
|---|---|
| `__main__.py` | CLI; imports pysits lazily so `check` and pure-Python commands work before R is installed |
| `config.py` | Run presets (`smoke`, `full_state`), crop-year window, recipes, all 27 UFs, and the `CLASSES` view over the catalog |
| `class_catalog.py` / `class_catalog.json` | Ordered class registry with names, groups, aliases, display names, and colors; catalog order pins national class codes, so the registry is append-only |
| `pipeline.py` | The sits workflow: cube → train → classify → smooth → label; review CSV export; cross-validation |
| `runs.py` | R-free run discovery and manifests through `write_run_manifest` / `load_manifest` |
| `experiment.py` | Band-aware sample cache paths and validation variant names; rejects unsafe rebalancing in k-fold validation |
| `samples.py` | Loads the canned `sitsdata` samples; merges sample sets |
| `labels.py` | The user label table: validation, dedupe, merging, spatial train/holdout split, extraction cache keys |
| `mapbiomas.py` | Era-calibrated sample generation from MapBiomas COGs |
| `postprocess.py` | Class priors and MapBiomas footprint constraints through `apply_class_prior`, `constrain_to_footprint`, and `constrain_footprints` |
| `geo.py` | Shared MODIS pixel-area, spatial-grid, and raster-sampling helpers |
| `benchmarks.py` | Named SIGA-MS comparisons and IBGE areas for every UF and Brazil |
| `cache.py` | Date-window purging for cached raw MODIS tiles |
| `prefetch.py` | Resumable parallel download of BDC COGs into the local cache, with integrity verification |
| `roi.py` | State boundaries from the IBGE malhas API, cached as GeoJSON in `data/roi/` |
| `areas.py` | Mosaic/clip classified tiles, per-class km² and %, preview PNG, benchmark comparison |
| `validation.py` | R-free map validation: raster point sampling, confusion matrix, accuracy metrics |
| `labeler/` + `web/` | FastAPI and SQLite active-learning labeler with a React/MapLibre SPA |
| `timelapse/` | Monthly EVI composites on a national grid, detector v1/v2 loss counter, backfill, frame rendering, and video assembly |
| `checkup.py` | The `check` command's dependency-ordered health checks |

pysits bridges Python to the R sits package via rpy2, which is why R is a
hard dependency — everything raster/tabular around the core workflow
(`areas.py`, `validation.py`, `mapbiomas.py`, `prefetch.py`) is pure Python
(rasterio/geopandas/pandas).

## Recipes

`config.RECIPES` keeps model and postprocessing settings reproducible:

| Recipe | Bands | Trees | Smoothing: window / neighbor fraction / strength | Prior `tau` | Footprint constraints | Legend |
|---|---|---:|---|---:|---|---|
| `v1` | NDVI, EVI | 100 | sits defaults: 9 / 0.5 / 20 | — | Urban | `mb-c10-v2` |
| `v3` | NDVI, EVI, NIR, MIR | 200 | 5 / 0.5 / 10 | — | Urban (2 km), Sugarcane (2 km), Coffee (1 km), Rice (3 km) | `mb-c10-v3` |
| `v3x` | NDVI, EVI, NIR, MIR | 200 | 5 / 0.5 / 10 | — | Urban (2 km), Sugarcane (2 km), Coffee (1 km), Rice (3 km) | `mb-c10-v3x` (+`Other_Crop`) |
| `v4` | NDVI, EVI, NIR, MIR | 200 | 5 / 0.5 / 10 | `0.12` | Urban (2 km), Sugarcane (2 km), Coffee (1 km), Rice (3 km) | `mb-c10-v3` |

The 2002–2025 historical national runs used `v1`; its unset smoothing fields
delegate to the sits defaults shown above. `scripts/recipe_v4.env` selects
`v4` (which adds the empirically tuned `prior_tau = 0.12` prevalence prior
evaluated via `scripts/sweep_prior_tau.py`, cutting 4-state area MAPE ~3.8×
while lifting sample OA +10.8pp over `v3` with zero retraining);
`scripts/recipe_v3.env` remains available for the unprioritized baseline.

## Legend mb-c10-v3

The Collection 10 training map is deliberately narrower than the shared class
catalog. MapBiomas code 62, Cotton, is omitted because it marks only sparse
standalone cotton; soybean followed by second-crop cotton is covered by code 39,
Soybean. Code 12 maps to a distinct Grassland class. Codes 5 and 6, mangrove
and floodable forest, both map to Forest. Cotton remains in
`class_catalog.json` for older legends and human labeling.

## Prerequisites

- macOS (Apple Silicon) with [Homebrew](https://brew.sh) and [uv](https://docs.astral.sh/uv/)
- Xcode Command Line Tools (`xcode-select --install`)

No BDC account or access token is required: the imagery lives on INPE's
open-data portal (<https://data.inpe.br/dados/>) and is served openly. sits
discovers it via the BDC STAC API (`https://data.inpe.br/bdc/stac/v1`). If a
`BDC_ACCESS_KEY` is set in the environment, sits uses it; it is optional.

## Setup

```sh
./scripts/bootstrap_macos.sh     # installs R (CRAN cask), sits/arrow/sitsdata, uv sync
uv run agro-predictor check      # verifies the whole chain — must be 5/5 PASS
```

`check` verifies, in dependency order: R, the R packages, the pysits/rpy2
bridge, BDC STAC reachability, and that a small test cube can be built.

## Quick start

```sh
uv run agro-predictor run --preset smoke     # ~55x50 km Dourados soy belt, ~10-30 min
open output/smoke/classified_preview.png
```

Then a full state with era-calibrated training (the recommended recipe):

```sh
uv run agro-predictor make-samples --state MS --start 2025-09-14 --end 2026-08-31
uv run agro-predictor prefetch --preset full --state MS --start 2025-09-14 --end 2026-08-31
uv run agro-predictor run --preset full --state MS --start 2025-09-14 --end 2026-08-31 \
    --local-data --samples-csv data/labels/mapbiomas_ms_2025-09-14_2026-08-31_train.csv
uv run agro-predictor validate-map --dir output/ms-2025-2026 --state MS \
    --points data/labels/mapbiomas_ms_2025-09-14_2026-08-31_holdout.csv
uv run agro-predictor areas --dir output/ms-2025-2026 --state MS --compare siga-ms-2024-25
```

## Command reference

| Command | What it does |
|---|---|
| global `-v` / `--verbose` | Enable debug logging when placed before the command |
| `check` | Verify the R/sits/pysits/BDC setup (must be 5/5 PASS) |
| `timelapse …` | Build monthly national EVI composites, counters, frames, and videos (see below) |
| `run` | Run the classification pipeline (see options below) |
| `prefetch` | Download a run's BDC imagery into the local cache |
| `cache purge` | Purge cached raw MODIS tiles in an inclusive date window |
| `make-samples` | Build era-calibrated training points from MapBiomas, auto-split train/holdout |
| `split-samples <csv>` | Spatially disjoint train/holdout split of any sits-schema CSV |
| `validate` | 5-fold cross-validation of the model (confusion matrix, kappa) |
| `validate-map` | Validate a classified run against reference points |
| `areas` | Per-class km², `pct`, and `pct_state` for a run, preview PNG, optional benchmark comparison |
| `constrain-urban` | Reclassify Urban pixels outside the buffered MapBiomas built-up footprint |
| `labels …` | Manage the ground-truth label table (see below) |
| `labeler …` | Manage and serve the active-learning web labeler (see below) |
| `fetch-roi` | Download and cache a state boundary (IBGE) |
| `samples-info` | Describe the canned training sample set |

`run` options:

- `--preset smoke|full` (default `smoke`) — smoke always uses the Dourados
  bbox; `full` classifies the whole state given by `--state` (default `MS`)
  and names the run `<uf>-<startyear>-<endyear>` under `output/`.
- `--start/--end`: crop-year window (default
  `2023-09-14`..`2024-08-31`). Keep `--start` on the day-257 composite,
  Sep 13 after a leap year or Sep 14 otherwise, to get the aligned 23 steps.
- `--recipe {v1,v3}`: apply one of the versioned settings bundles in
  `config.RECIPES`; explicit model or smoothing flags override the recipe.
- `--samples-csv <train.csv>` — train only on era samples extracted at these
  points (from `make-samples`).
- `--human-labels-csv <csv>`: merge a frozen labeler export into the base
  `--samples-csv`; the base CSV is required.
- `--no-labels` — ignore `labels.csv`, train on canned samples only.
- `--local-data` — classify from the prefetched cache instead of streaming;
  errors out with the exact `prefetch` command if files are missing.
- `--name`, `--memsize` (GB), `--multicores` — run-name and hardware
  overrides (full-state default: 12 GB, 6 cores).
- `--smooth-window-size`, `--smooth-neigh-fraction`, and
  `--smooth-smoothness`: override Bayesian smoothing parameters;
  `--smooth-per-tile` gives every tile an independent chunk plan.
- `--prior-tau`: weight class probabilities by the MapBiomas state prior;
  `--footprint-classes` selects a comma-separated subset of Urban, Sugarcane,
  Coffee, and Rice for MapBiomas footprint constraints.

`validate` accepts `--recipe {v1,v3}`, `--prior-tau`,
`--footprint-classes`, and `--human-labels-csv` for configuration parity with
`run`, as well as `--samples-csv`, `--no-labels`, and `--multicores`.
`--holdout-csv` selects independent-holdout mode; `--local-data` can extract
missing train and holdout caches. K-fold validation requires the band-aware
`.rds` cache created by a prior `run`. Validation scores the random forest and
does not run smoothing or raster postprocessing. Summaries are saved under
`output/validation/`.

`make-samples` accepts `--out` for the destination CSV, `--no-cache` to read
the MapBiomas rasters again, and repeatable
`--extra-bbox LON_MIN,LAT_MIN,LON_MAX,LAT_MAX,WINDOWS` regions. Its class
floor is 80 usable points from at least 3 sampling windows.

`validate-map` treats a points file named `mapstrat_*.csv` as
map-stratified. When `areas.csv` is present, `accuracy.json` includes Olofsson
post-stratified accuracy and area estimates with standard errors and 95%
confidence-interval half-widths.

`constrain-urban` requires `--dir`; `--max-distance-m` overrides its 2,000 m
buffer. Re-run `areas` and `validate-map` afterward to refresh derived files.

`cache purge` requires inclusive `--start` and `--end` dates. `--cache-dir`
overrides `data/cache/mod13q1/`, `--keep-tiles` preserves comma-separated tile
IDs, and `--dry-run` reports what would be deleted.

`split-samples` accepts `--holdout-fraction` (0.2), `--cell-deg` (0.5) and
`--seed` (42): points are grouped into grid cells and whole cells are assigned
to the holdout, so train and holdout are spatially disjoint. A class that is
irreducibly co-located falls back to a point-level split with a loud warning.

`labeler` subcommands:

| Subcommand | What it does |
|---|---|
| `labeler runs` | List completed runs and their manifests |
| `labeler build-candidates` | Persist a review queue for `--run` using `uncertainty`, `stratified`, `high_confidence`, or `mixed` selection |
| `labeler serve` | Serve the local FastAPI application |
| `labeler export` | Freeze approved annotations for `--run` into train and holdout CSVs |
| `labeler compare` | Compare validation metrics for the runs supplied to `--runs` against `--points` |

`timelapse` subcommands:

| Subcommand | What it does |
|---|---|
| `timelapse backfill` | Fetch, composite, verify, and optionally render the required `--from` / `--to` month range |
| `timelapse baseline` | Build calendar-month EVI baselines |
| `timelapse fetch` | Fetch one raw source `--month` |
| `timelapse composite` | Fetch and build one verified monthly composite |
| `timelapse counter` | Replay the cumulative vegetation-loss counter |
| `timelapse render` | Render national, UF, or all frames for a month range |
| `timelapse video` | Assemble existing frames into an H.264 video |
| `timelapse status` | Show manifest state over an optional month range |
| `timelapse verify` | Verify a month range and reset bad composites |

`timelapse counter` accepts paired `--from` / `--to` bounds,
`--detector {v1,v2}`, and a `--params` JSON object that overrides detector
fields. `--window UF` limits replay to one state's cached grid window;
`--no-mask` disables the default Brazil land mask.

## Ground truth labels

The correction loop: add or import labels → run → inspect
`output/<run>/review.csv` (prediction vs. your label at each point,
mismatches first) → correct or extend the labels → re-run.

The git-tracked table is `data/labels/labels.csv`:

| Columns | Content |
|---|---|
| `longitude, latitude, start_date, end_date, label` | sits-native sample fields |
| `source, note, added_on` | provenance |

Omitted dates default to the crop-year window. Labels may use the built-in
classes or add new ones such as `Sugarcane`; new classes appear in the map
legend and receive automatic preview colors (the full registry with display
names and colors is `class_catalog.json`, exposed through `config.CLASSES`).

```sh
uv run agro-predictor labels add --lon -55.3 --lat -21.5 --label Sugarcane
uv run agro-predictor labels import points.csv
uv run agro-predictor labels list
uv run agro-predictor labels summary
uv run agro-predictor labels extract          # warm the extraction cache (ROI = the labels' own bbox)
uv run agro-predictor labels review --run smoke   # rebuild review.csv for a past run
```

- When `labels.csv` has entries, `run` and `validate` use them automatically
  (unless `--samples-csv` or `--no-labels` is given).
- A class needs on the order of dozens of points to influence the random
  forest; the pipeline warns below 20 samples. Classes with fewer samples
  than the five folds are excluded from `validate`.
- A handful of mismatches in `review.csv` is expected; that is the correction
  loop working.
- `data/labels/cache/` holds extracted time series keyed by a content hash of
  the labels + window + bands. It is gitignored and safe to delete;
  re-extraction is automatic. Similarly, editing an era-sample CSV
  invalidates its `.rds` caches and the next `run`/`validate` re-extracts.

## Web labeler

`uv sync` installs both default dependency groups, including the FastAPI,
SQLAlchemy, and Uvicorn labeler stack. The SQLite database defaults to
`data/labeler/labeler.sqlite`; the React/MapLibre application lives in `web/`
and `labeler serve` serves `web/dist/` when it has been built.

```sh
uv run agro-predictor labeler runs
uv run agro-predictor labeler build-candidates --run ms-2025-2026-v3
uv run agro-predictor labeler serve
uv run agro-predictor labeler export --run ms-2025-2026-v3
```

The SPA starts candidate builds through
`POST /api/runs/{run}/candidates/build` and polls the job endpoint at
`GET /api/runs/{run}/candidates/build/{job_id}`. Export freezes eligible
confirm/correct annotations into `data/labels/web_<run>_train.csv` and
`data/labels/web_<run>_holdout.csv`. Pass the train file as
`--human-labels-csv` alongside the MapBiomas base `--samples-csv` to `run` or
`validate`; the spatially frozen holdout remains separate.

## Outputs

Each run writes to `output/<run-name>/`:

| File | Content |
|---|---|
| `*_probs_v1.tif` | per-class probability cube |
| `*_bayes_v1.tif` | Bayesian-smoothed probabilities |
| `*_class_v1.tif` | final labeled map (open in QGIS) |
| `*_class_mosaic.tif` / `*_clipped.tif` | merged (and boundary-clipped) final map for multi-tile runs |
| `classified_preview.png` | rendered map with legend and per-class percentages |
| `run_labels.json` | map legend + run window; needed by `labels review`, `areas`, `validate-map` |
| `areas.csv` / `areas.json` | per-class pixels, km², `pct`, and `pct_state` percentages |
| `training_labels.csv` | labels table at training start |
| `review.csv` | predicted vs. user label at each labeled point |
| `validation/` | `validate-map` artifacts: sampled points, confusion matrix, `accuracy.json` |

### Areas and benchmarks

`areas` mosaics a run's classified tiles if needed, clips to the state
boundary (skip with `--no-clip`), computes per-class km² and percentages,
regenerates the preview, and checks the clipped total against the IBGE state
area. `--compare <benchmark>` additionally writes `benchmark_delta.csv`
against a published land-use table (currently `siga-ms-2023-24` and
`siga-ms-2024-25`), aggregating model classes into benchmark categories
(e.g. all soy rotations → "soybean"; Cerrado/Forest/Wetland/Grassland →
"native").

Area reporting is national in scope: `benchmarks/ibge_state_areas_km2.json`
covers all 27 UFs. In `areas.csv` and `areas.json`, `pct` is a class's share
of classified pixels, while `pct_state` is its share of the UF's official IBGE
area.

```sh
uv run agro-predictor areas --dir output/ms-2025-2026 --state MS --compare siga-ms-2024-25
```

## Benchmarks and the scorecard

The machine-readable files in `benchmarks/*.json` are the source of truth for
IBGE state areas and the CONAB, MapBiomas, and PRODES reference series. Each
reference file records sources, retrieval date, units, notes, and its series;
`benchmarks/scorecard_gates.json` contains the release thresholds.

```sh
uv run python scripts/score_ground_truth.py --gate benchmarks/scorecard_gates.json
```

The scorecard prints an executive summary (gate pass/fail status, national series
verdicts, loss-counter totals/timing, and state-level Olofsson cross-checks) with
inline reading guides, saves both JSON and Markdown under `output/scorecard/`, and
exits nonzero when a configured gate fails. `scripts/make_map_holdout.py` draws a
reference sample stratified by mapped class, labels it from MapBiomas, excludes
training neighborhoods, and writes the `mapstrat_*.csv` input recognized by
`validate-map`.

### Amazon Frontier Atlas & Forest & Furrow

- `reports/amazon_atlas/` holds the tracked source for the interactive 25-year Legal
  Amazon report (see `reports/amazon_atlas/README.md`). Its generated assets and
  standalone HTML live in `output/amazon-report/site/`:

```sh
uv run python reports/amazon_atlas/07_page.py                       # rebuild HTML/CSS/JS
python3 -m http.server 8080 --directory output/amazon-report/site   # view local.html
```

- `reports/forest_furrow/` builds the updated, Brazil-masked local edition of
  **Forest & Furrow** (see `reports/forest_furrow/README.md`) into
  `output/forest-furrow/site/`:

```sh
uv run python reports/forest_furrow/build.py                        # build assets + HTML
python3 -m http.server 8081 --directory output/forest-furrow/site   # view index.html
```

## Loss counter

The timelapse workflow builds quality-masked monthly maximum-EVI composites on
a fixed 250 m Brazil Albers grid. `timelapse baseline` computes calendar-month
mean, observation-count, MAD, and p75 baselines from 2000–2004. By default,
`timelapse counter` tallies only pixels inside the union of all 27 state
boundaries; `--no-mask` is the explicit unmasked diagnostic mode.

Detector v1 marks loss after an absolute EVI decline of 1,500 persists for 6
consecutive gap-filled months. Detector v2 defaults to the mean baseline, the
larger of a 1,500 absolute threshold or 3 MAD, an EVI fraction below 0.65 of
baseline, and 6 of 6 observed months. Its `--params` JSON can change
`baseline_stat`, `threshold_abs`, `mad_k`, `fraction`, `persistence_m`,
`persistence_n`, `demean_block_px`, `recovery_months`, `recovery_m`, and
`recovery_green_fraction`. Use `--window UF` for a state-only replay while
tuning.

Every replay writes cumulative `counter.json` and
`counter_attribution.json`, which attributes confirmed pixels to the month of
first surviving decline and aggregates km² by month, calendar year, and
PRODES year. `scripts/sweep_counter_params.py` runs a supplied detector grid
over the required `--ufs`, `--from`, `--to`, and `--out` settings and scores
each state-level result against PRODES.

## Local data cache (flaky networks)

On networks where COG streaming is unreliable, download first, then classify
offline:

```sh
uv run agro-predictor prefetch --preset full --state MS
uv run agro-predictor run --preset full --state MS --local-data
```

`prefetch` lists the run's assets via the BDC STAC API and downloads them
with 4 parallel workers into `data/cache/mod13q1/` (shared across runs;
gitignored). Downloads resume via HTTP range requests, sizes are verified
against the STAC metadata, every file is opened with rasterio to catch
corruption, and corrupt files are re-downloaded once before failing. The
streaming path is also hardened: GDAL HTTP retry/timeout defaults are set so
a dropped connection retries instead of stalling the classification (any
`GDAL_HTTP_*` variables you set yourself win).

## Development

The local checks mirror `.github/workflows/ci.yml`:

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
python3 benchmarks/validate_benchmarks.py
(cd web && npm test && npm run build)
```

CI syncs the frozen Python environment, enforces Ruff lint/format, `mypy`,
benchmark validation, and `pytest` without `repo_data` or `network` tests, plus
a `web` job that runs Vitest and the TypeScript/Vite build. Pytest registers
`slow`, `subprocess`, `repo_data`, and `network`; the project configuration
excludes `network` by default.

## Known limitations

- **Sample transfer** (canned samples): collected in Mato Grosso in
  2006–2016. Outside that source region, land
  cover absent from that set — Pantanal wetlands, open water, sugarcane,
  planted forest — is forced into the nearest available class, and Terra's
  orbital drift shifts recent-year signatures. Prefer `make-samples` +
  `--samples-csv` for recent crop years; treat canned-sample maps as a
  pipeline baseline, not a publishable product.
- **Loss timing**: current Brazil-masked scorecards have annual correlation
  around `r = -0.6` versus PRODES, with observed values from about -0.56 to
  -0.66. Annual attribution is under revision through detector v2 and its
  parameter sweep.
- **Ground Truth levels**: the working bias ranges are about 1.2 to 1.4x for
  soybean and 2 to 3x for sugarcane; current national scorecard means are
  about 1.42x and 2.44x. These remain open until the recipe v3 re-sweep and
  scorecard refresh complete.
- **Weak reference labels**: MapBiomas-derived holdouts are self-referential
  weak labels, not independent field validation. `validate-map` measures map
  consistency with MapBiomas and is credible only when those points were
  excluded from training.
- Single crop year per run (change dates via `--start/--end`).

## Troubleshooting

- **`import pysits` fails / R_HOME errors** — `export R_HOME="$(R RHOME)"`; if
  R was upgraded, rebuild the bridge:
  `uv pip install --force-reinstall --no-deps --no-binary :all: rpy2-rinterface`.
- **Formula R vs cask R** — the bootstrap uses the Homebrew `r` formula, which
  compiles every CRAN package from source (~1 h first run; sf/terra need the
  gdal/proj/geos/udunits libraries the script installs). With admin rights,
  `brew install --cask r` + CRAN's prebuilt binaries is much faster — but
  never mix the two R installations.
- **pandas 3 incompatibility** — pysits 1.5.4 imports `pandas._typing.Self`,
  removed in pandas 3; this project pins `pandas<3` (already handled in
  pyproject.toml).
- **Timeline mismatch error**: the cube window must contain exactly 23
  MOD13Q1 composites; use the day-257 composite, Sep 13 after a leap year or
  Sep 14 otherwise (for example, `2023-09-14`). A Sep 1 start pulls in the
  overlapping Aug 29 composite and yields 24.
- **Crash mid-classification** — `--memsize` larger than available RAM kills
  the R session with an opaque rpy2 error; lower it.
- **Classification stalls forever** — usually COG streaming on a flaky
  network; use `prefetch` + `--local-data`.
- **`sitsdata` install is slow** — it is a large data package fetched from
  GitHub once.
