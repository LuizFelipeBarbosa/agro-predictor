# Amazon Frontier Atlas

Source code and build pipeline for the **Amazon Frontier Atlas**, an interactive
report tracing 25 crop years (2001/02–2025/26) of Brazil's Legal Amazon pixel by
pixel, checked against INPE PRODES, CONAB, and MapBiomas.

- **Tracked source**: `reports/amazon_atlas/` (this directory)
- **Generated data & built site** (gitignored): `output/amazon-report/`
  - `raw/` — IBGE & TerraBrasilis reference shapefiles/rasters
  - `work/` — memory-mapped raster stacks and trajectory arrays
  - `site/index.html` & `site/local.html` — built standalone interactive atlas
  - `site/assets/` — compressed map layers, posters, and Sentinel-2 true-colour lenses

## Viewing the built report locally

Serve `output/amazon-report/site/` over HTTP (needed because the page fetches
compressed map assets from `assets/`):

```sh
python3 -m http.server 8080 --directory output/amazon-report/site
# then open http://127.0.0.1:8080/local.html
```

## Pipeline stages

| Stage | Script | Output |
|---|---|---|
| 0 | `00_download.sh` | Downloads IBGE Legal Amazon/biome/municipality boundaries and TerraBrasilis PRODES/TI/UC datasets into `output/amazon-report/raw/` |
| 1 | `01_geo.py`, `01b_prodes.py` | Rasterizes boundaries, biomes, protected areas, and PRODES increments onto the atlas grid |
| 2 | `02_stack.py` | Stacks the 25 annual national land-use mosaics (`output/year-sweep/`) into the Legal Amazon window |
| 3 | `03_trajectories.py` (`traj_core.py`) | Computes per-pixel land-use trajectories (forest → pasture → crop relay, lags, persistence) |
| 4 | `04_cells.py`, `04a_evi.py`, `04b_poster.py` | Builds 1.25 km display cells, August EVI greenness layers, and the hero poster |
| 5 | `05_lenses.py` | Renders high-resolution Sentinel-2 true-colour "Up close" lens sites |
| 6 | `06_data.py` | Aggregates JSON payloads for the interactive charts, tables, and trust checks |
| 7 | `07_page.py` | Inlines `page.css` and `page_*.js` into `page.html` to produce `site/index.html` and `site/local.html` |

To rebuild just the HTML/CSS/JS report after editing the page templates or scripts:

```sh
uv run python reports/amazon_atlas/07_page.py
```
