# Forest & Furrow

Reproducible source and builder for *Forest & Furrow* — 26 years of Brazilian canopy loss and agricultural expansion from MODIS 250 m orbit (2000–2026), audited against INPE PRODES, CONAB, and MapBiomas Collection 10.

- **Tracked source:** `reports/forest_furrow/` (`build.py`, `page.html`, `page.css`, `page.js`)
- **Built site** (gitignored): `output/forest-furrow/site/index.html` + `assets/`

## Design & Data Highlights

1. **Archival Cartographic Monograph layout:** Single warm-paper canvas (`#F8F6F1`), zero card boxes or pill bloat, `Source Serif 4` + `IBM Plex Sans` typography, hairline rules, asymmetric prose/margin-note rows, and booktabs data tables.
2. **Paper-native transparent maps with projected borders:** Exports transparent RGBA WebP frames for both July 2001 / July 2026 EVI (Albers equal-area) and all 25 annual land-use mosaics (MODIS Sinusoidal), overlaid with simplified vector borders for all 27 IBGE states from `data/roi/`.
3. **Direct-labeled SVG visualizations:**
   - Paired national EVI + Rondônia BR-364 curtain comparison
   - Cumulative & annual Brazil-masked loss (`438,663 km²`) vs. INPE PRODES with drought annotations and quarterly seasonal matrix
   - Unified 25-year National Crop Atlas (scrubber, in-place 2001/02 vs. 2025/26 compare, live proportional class bars, and 4-era filmstrip)
   - Major crops (Soy & Sugarcane) vs. CONAB plus 5 individual-scale small multiples (Rice, Coffee, Cotton, Pasture, Forest) with dashed official benchmarks
   - Diverging zero-baseline net-change chart (`2001/02 = 0`) and indexed pace chart (`2001/02 = 100`)
   - 2D Benchmark Calibration scatter (`r` vs. log-scale `Mapped ÷ Reference`) paired with Mato Grosso soy verification

## Building and viewing locally

```sh
uv run python reports/forest_furrow/build.py           # full build (images + data + HTML)
uv run python reports/forest_furrow/build.py --html-only  # fast HTML/CSS/JS/data rebuild
python3 -m http.server 8081 --directory output/forest-furrow/site
# open http://127.0.0.1:8081/
```
