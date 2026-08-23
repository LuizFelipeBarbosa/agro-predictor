"""Build monthly EVI baselines and a cumulative vegetation-loss counter."""

import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS

from agro_predictor import config
from agro_predictor.timelapse import render
from agro_predictor.timelapse.grid import GridSpec

BASELINE_YEARS = ("2000", "2001", "2002", "2003", "2004")
THRESHOLD_EVI = 1500
PERSISTENCE_MONTHS = 6
COUNTER_LABEL = "Vegetation loss since 2000"


def baseline_path(calendar_month: str) -> Path:
    """Return the baseline GeoTIFF path for a calendar month from ``01`` to ``12``."""
    return config.TIMELAPSE_ROOT / "baseline" / f"{calendar_month}.tif"


def _write_baseline(path: Path, values: np.ndarray, grid: GridSpec) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with rasterio.open(
            temporary_path,
            "w",
            driver="GTiff",
            dtype="int16",
            count=1,
            width=grid.width,
            height=grid.height,
            crs=CRS.from_wkt(grid.crs_wkt),
            transform=grid.transform,
            nodata=grid.nodata,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            BIGTIFF="IF_SAFER",
        ) as destination:
            destination.write(values, 1)
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def build_baseline(grid: GridSpec) -> None:
    """Build one valid-pixel mean baseline for each calendar month."""
    shape = (grid.height, grid.width)
    for month_number in range(1, 13):
        calendar_month = f"{month_number:02d}"
        running_sum = np.zeros(shape, dtype=np.float32)
        running_count = np.zeros(shape, dtype=np.uint8)
        source_count = 0

        for year in BASELINE_YEARS:
            month = f"{year}-{calendar_month}"
            path = render.composite_path(month)
            if not path.exists():
                print(f"baseline {calendar_month}: no composite for {month}, skipping")
                continue

            with rasterio.open(path) as source:
                composite = source.read(1).astype(np.int16, copy=False)
            valid = composite != grid.nodata
            running_sum[valid] += composite[valid]
            running_count[valid] += 1
            source_count += 1
            del composite, valid

        if source_count == 0:
            raise ValueError(
                f"Cannot build baseline for calendar month {calendar_month}: "
                f"no composites found for baseline years {BASELINE_YEARS[0]}-"
                f"{BASELINE_YEARS[-1]}"
            )

        baseline = np.full(shape, grid.nodata, dtype=np.int16)
        has_sources = running_count > 0
        baseline[has_sources] = np.rint(
            running_sum[has_sources] / running_count[has_sources]
        ).astype(np.int16)
        _write_baseline(baseline_path(calendar_month), baseline, grid)


def compute_counter(months_list: list[str], grid: GridSpec) -> Path:
    """Write and return the cumulative converted-area time series."""
    missing_baselines = [
        calendar_month
        for calendar_month in (f"{month_number:02d}" for month_number in range(1, 13))
        if not baseline_path(calendar_month).exists()
    ]
    if missing_baselines:
        raise ValueError(
            "Missing baseline calendar month(s) "
            f"{', '.join(missing_baselines)}; run `timelapse baseline` first"
        )

    shape = (grid.height, grid.width)
    streak = np.zeros(shape, dtype=np.uint8)
    converted = np.zeros(shape, dtype=bool)
    fill = render.FillState(grid)
    values: dict[str, float] = {}

    for month in months_list:
        composite_path = render.composite_path(month)
        if not composite_path.exists():
            print(f"counter: composite missing for {month}, skipping (streak held)")
            # A data gap is evidence of neither recovery nor continued loss, so
            # the streak is held unchanged instead of being reset or advanced.
            continue

        with rasterio.open(composite_path) as source:
            composite = source.read(1).astype(np.int16, copy=False)
        fill.update(composite)
        del composite

        with rasterio.open(baseline_path(month[-2:])) as source:
            baseline = source.read(1).astype(np.int16, copy=False)

        # Every pixel is in exactly one state: no current evidence, confidently
        # below its baseline, or confidently not below its baseline.
        no_evidence = ~fill.valid | (baseline == grid.nodata)
        below = ~no_evidence & (fill.filled < (baseline - THRESHOLD_EVI))
        not_below = ~no_evidence & ~below

        np.add(streak, 1, out=streak, where=below)
        np.minimum(streak, PERSISTENCE_MONTHS, out=streak)
        streak[not_below] = 0
        converted |= streak >= PERSISTENCE_MONTHS
        values[month] = round(float(converted.sum()) * 0.0625, 1)
        del baseline, no_evidence, below, not_below

    output_path = config.TIMELAPSE_ROOT / "counter.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as destination:
            json.dump(
                {"label": COUNTER_LABEL, "unit": "km²", "values": values},
                destination,
            )
            destination.write("\n")
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return output_path
