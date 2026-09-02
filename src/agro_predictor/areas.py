"""Area summaries and previews for classified rasters."""

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask

from agro_predictor import benchmarks, config, roi, runs
from agro_predictor.benchmarks import (
    SIGA_MS_2023_24,  # noqa: F401 - compatibility re-export
    SIGA_MS_2024_25,  # noqa: F401 - compatibility re-export
)
from agro_predictor.config import CLASS_NAMES, class_style
from agro_predictor.geo import pixel_area_km2

log = logging.getLogger(__name__)


def load_run_legend(run_dir: Path) -> list[dict]:
    """Load the code-to-class legend recorded for a run."""
    labels_path = run_dir / "run_labels.json"
    if labels_path.exists():
        legend = runs.load_manifest(run_dir).legend
    else:
        log.warning(
            f"warning: no run manifest found at {labels_path}; using canned classes as fallback"
        )
        legend = runs.legend_entries(sorted(config.CANNED_CLASSES))

    return [
        {
            "code": entry.code,
            "name": entry.name,
            "display": entry.display,
            "color": entry.color,
        }
        for entry in legend
    ]


def merge_tiles(tifs: list[Path], dest: Path) -> None:
    import rasterio
    from rasterio.merge import merge

    sources = [rasterio.open(tif) for tif in tifs]
    try:
        mosaic, transform = merge(sources)
        meta = sources[0].meta | {
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform,
            "compress": "deflate",
        }
        with rasterio.open(dest, "w", **meta) as out:
            out.write(mosaic)
    finally:
        for src in sources:
            src.close()


def find_or_build_mosaic(run_dir: Path) -> Path:
    """Return the run's mosaic tif, merging per-tile classifications if needed."""
    run_dir = Path(run_dir)
    class_tifs = sorted(
        tif
        for tif in run_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not tif.stem.endswith("_clipped")
    )

    mosaics = sorted(run_dir.glob("*_class_mosaic.tif"))
    mosaic_tif = run_dir / f"{run_dir.name}_class_mosaic.tif"
    if mosaics:
        existing_mosaic = (
            mosaic_tif
            if mosaic_tif in mosaics
            else max(mosaics, key=lambda tif: tif.stat().st_mtime)
        )
        if len(mosaics) > 1:
            log.info(f"Multiple mosaics found; using {existing_mosaic.name}")
        if not class_tifs or existing_mosaic.stat().st_mtime >= max(
            tif.stat().st_mtime for tif in class_tifs
        ):
            return existing_mosaic

    if not class_tifs:
        raise FileNotFoundError(f"No classified GeoTIFFs found in {run_dir}")
    if not mosaics and len(class_tifs) == 1:
        return class_tifs[0]

    merge_tiles(class_tifs, mosaic_tif)
    log.info(f"Mosaic saved: {mosaic_tif}")
    return mosaic_tif


def clip_to_boundary(class_tif: Path, boundary, dest: Path) -> Path:
    """Clip a classified raster to a boundary and return the destination."""
    with rasterio.open(class_tif) as src:
        raster_boundary = boundary.to_crs(src.crs)
        nodata = src.nodata if src.nodata is not None else 255
        clipped, transform = mask(
            src,
            raster_boundary.geometry,
            crop=True,
            all_touched=False,
            nodata=nodata,
        )
        meta = src.meta | {
            "height": clipped.shape[1],
            "width": clipped.shape[2],
            "transform": transform,
            "nodata": nodata,
            "compress": "deflate",
        }

    with rasterio.open(dest, "w", **meta) as out:
        out.write(clipped)
    return dest


def class_areas(
    class_tif: Path,
    legend: list[dict],
    state_km2: float | None = None,
) -> pd.DataFrame:
    """Compute classified pixel counts, areas, and percentages."""
    with rasterio.open(class_tif) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata

    return class_areas_from_array(data, transform, nodata, legend, state_km2=state_km2)


def class_areas_from_array(
    data: np.ndarray,
    transform,
    nodata,
    legend: list[dict],
    state_km2: float | None = None,
) -> pd.DataFrame:
    """Compute class areas from an in-memory classified raster."""
    nodata = nodata if nodata is not None else 255
    area_per_pixel = pixel_area_km2(transform)

    valid_values = data[data != nodata]
    counts = np.bincount(valid_values.ravel()) if valid_values.size else np.array([])
    pixels_by_code = {
        entry["code"]: int(counts[entry["code"]]) if entry["code"] < len(counts) else 0
        for entry in legend
    }
    total_pixels = sum(pixels_by_code.values())

    rows = []
    for entry in legend:
        pixels = pixels_by_code[entry["code"]]
        km2 = pixels * area_per_pixel
        rows.append(
            {
                "code": entry["code"],
                "name": entry["name"],
                "display": entry["display"],
                "pixels": pixels,
                "km2": km2,
                "pct": pixels / total_pixels * 100 if total_pixels else 0.0,
                "pct_state": km2 / state_km2 * 100 if state_km2 else np.nan,
            }
        )

    total_km2 = total_pixels * area_per_pixel
    rows.append(
        {
            "code": pd.NA,
            "name": pd.NA,
            "display": pd.NA,
            "pixels": total_pixels,
            "km2": total_km2,
            "pct": 100.0 if total_pixels else 0.0,
            "pct_state": total_km2 / state_km2 * 100 if state_km2 else np.nan,
        }
    )
    return pd.DataFrame(rows)


def compare_to_benchmark(areas_df: pd.DataFrame, benchmark_key: str) -> pd.DataFrame:
    """Compare modeled class percentages with a named benchmark."""
    benchmark = benchmarks.BENCHMARKS[benchmark_key]
    class_rows = areas_df[areas_df["code"].notna()]
    rows = []

    for category, class_names in benchmarks.BENCHMARK_CATEGORIES.items():
        model_pct = class_rows.loc[class_rows["name"].isin(class_names), "pct_state"].sum()
        benchmark_pct = benchmark.get(category, np.nan)
        rows.append(
            {
                "category": category,
                "model_pct": model_pct,
                "benchmark_pct": benchmark_pct,
                "delta_pp": model_pct - benchmark_pct,
                "denominator": "state_area",
            }
        )

    covered_classes = {
        class_name
        for class_names in benchmarks.BENCHMARK_CATEGORIES.values()
        for class_name in class_names
    }
    for _, row in class_rows.loc[~class_rows["name"].isin(covered_classes)].iterrows():
        if isinstance(row["display"], str):
            display = row["display"]
        elif row["name"] in CLASS_NAMES:
            display = class_style(row["name"]).display
        else:
            display = row["name"]
        rows.append(
            {
                "category": display,
                "model_pct": row["pct_state"],
                "benchmark_pct": np.nan,
                "delta_pp": np.nan,
                "denominator": "state_area",
            }
        )

    return pd.DataFrame(
        rows,
        columns=("category", "model_pct", "benchmark_pct", "delta_pp", "denominator"),
    )


def render_preview(
    class_tif: Path,
    legend: list[dict],
    path: Path,
    boundary=None,
    areas_df=None,
    *,
    data=None,
    transform=None,
    crs=None,
) -> None:
    """Render a classified GeoTIFF and its legend to a PNG."""
    from matplotlib import colors as mcolors
    from matplotlib import patches
    from matplotlib import pyplot as plt
    from rasterio.transform import array_bounds

    if (data is None) != (transform is None):
        raise ValueError("data and transform must be provided together")
    if data is None:
        with rasterio.open(class_tif) as src:
            data = src.read(1)
            transform = src.transform
            crs = src.crs
    elif boundary is not None and crs is None:
        with rasterio.open(class_tif) as src:
            crs = src.crs

    bounds = array_bounds(data.shape[0], data.shape[1], transform)

    ordered_legend = sorted(legend, key=lambda entry: entry["code"])
    colors = [entry["color"] for entry in ordered_legend]
    masked = np.ma.masked_outside(data, 1, len(ordered_legend))
    west, south, east, north = bounds

    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    ax.imshow(
        masked,
        cmap=mcolors.ListedColormap(colors),
        vmin=1,
        vmax=len(ordered_legend),
        interpolation="nearest",
        extent=(west, east, south, north),
        origin="upper",
    )
    if boundary is not None:
        boundary.to_crs(crs).plot(
            ax=ax,
            edgecolor="black",
            facecolor="none",
            linewidth=0.8,
        )
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)

    pct_by_code = {}
    if areas_df is not None:
        pct_by_code = {
            int(row["code"]): row["pct"] for _, row in areas_df[areas_df["code"].notna()].iterrows()
        }
    handles = []
    for entry in ordered_legend:
        label = entry["display"]
        if entry["code"] in pct_by_code:
            label += f" — {pct_by_code[entry['code']]:.1f}%"
        handles.append(patches.Patch(color=entry["color"], label=label))

    ax.set_axis_off()
    ax.set_title(class_tif.stem, fontsize=9)
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    log.info(f"Preview saved: {path}")


def compute_run_areas(
    run_dir: Path,
    state: str | None = "MS",
    clip: bool = True,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """Build run-level area artifacts from existing classified rasters."""
    run_dir = Path(run_dir)
    mosaic_tif = find_or_build_mosaic(run_dir)

    boundary = None
    boundary_path = None
    source_tif = mosaic_tif
    normalized_state = state.upper() if state else None
    if clip:
        if normalized_state is None:
            raise ValueError("state is required when clipping to a boundary")
        uf = normalized_state.lower()
        boundary_path = config.ROI_DIR / f"{uf}_boundary.geojson"
        if not boundary_path.exists():
            roi.fetch_state_boundary(uf)
        boundary = roi.load_roi(boundary_path)
        clipped_tif = mosaic_tif.with_name(f"{mosaic_tif.stem}_clipped.tif")
        if not clipped_tif.exists() or clipped_tif.stat().st_mtime <= mosaic_tif.stat().st_mtime:
            clip_to_boundary(mosaic_tif, boundary, clipped_tif)
        source_tif = clipped_tif

    legend = load_run_legend(run_dir)
    state_km2 = benchmarks.state_area_km2(normalized_state) if normalized_state else None
    with rasterio.open(source_tif) as src:
        data = src.read(1)
        transform = src.transform
        nodata = src.nodata
        source_crs = src.crs

    areas_df = class_areas_from_array(data, transform, nodata, legend, state_km2=state_km2)
    areas_df.to_csv(run_dir / "areas.csv", index=False)

    source_pixel_area = pixel_area_km2(transform)
    payload = {
        "run": run_dir.name,
        "source": str(source_tif),
        "boundary": str(boundary_path) if boundary_path is not None else None,
        "state": normalized_state,
        "ibge_km2": state_km2,
        "pixel_area_km2": source_pixel_area,
        "generated_on": date.today().isoformat(),  # noqa: DTZ011
        "rows": json.loads(areas_df.to_json(orient="records")),
    }
    (run_dir / "areas.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    try:
        render_preview(
            source_tif,
            legend,
            run_dir / "classified_preview.png",
            boundary=boundary,
            areas_df=areas_df,
            data=data,
            transform=transform,
            crs=source_crs,
        )
    except Exception:  # noqa: BLE001, RUF100 — tabular area outputs remain useful without a preview
        log.exception("Preview rendering failed")
        log.warning("Mosaic/preview failed; open the tif in QGIS instead.")

    if benchmark:
        comparison = compare_to_benchmark(areas_df, benchmark)
        comparison.to_csv(run_dir / "benchmark_delta.csv", index=False)
        log.info(comparison.to_string(index=False))

    log.info(areas_df.to_string(index=False))
    if state_km2 is not None:
        total_km2 = areas_df.iloc[-1]["km2"]
        difference_pct = (total_km2 - state_km2) / state_km2 * 100
        log.info(
            f"TOTAL: {total_km2:,.2f} km2 vs IBGE reference {state_km2:,.2f} km2 "
            f"({difference_pct:+.2f}% difference)"
        )
    return areas_df
