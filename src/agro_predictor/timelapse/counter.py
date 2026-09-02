"""Build monthly EVI baselines and a cumulative vegetation-loss counter."""

import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.timelapse import render
from agro_predictor.timelapse.grid import GridSpec

BASELINE_YEARS = ("2000", "2001", "2002", "2003", "2004")
THRESHOLD_EVI = 1500
PERSISTENCE_MONTHS = 6
COUNTER_LABEL = "Vegetation loss since 2000"
STRIP_ALIGNMENT = 512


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


def _load_checkpoint(
    path: Path,
    *,
    grid_id: str,
    months_list: list[str],
    strip_rows: int,
    masked: bool,
    total_strips: int,
) -> tuple[int, dict[str, int]] | None:
    try:
        with path.open(encoding="utf-8") as source:
            payload = json.load(source)
    except (OSError, json.JSONDecodeError):
        print(f"counter: checkpoint {path} is unreadable; discarding it")
        return None

    metadata_matches = (
        isinstance(payload, dict)
        and payload.get("grid_id") == grid_id
        and payload.get("months") == months_list
        and payload.get("strip_rows") == strip_rows
        and payload.get("masked") is masked
    )
    if metadata_matches:
        next_strip = payload.get("next_strip")
        counts = payload.get("counts")
        state_is_valid = (
            type(next_strip) is int
            and 0 <= next_strip <= total_strips
            and isinstance(counts, dict)
            and set(counts) == set(months_list)
            and all(type(counts[month]) is int and counts[month] >= 0 for month in months_list)
        )
        if state_is_valid:
            return next_strip, {month: counts[month] for month in months_list}

    print(f"counter: checkpoint {path} does not match this replay; discarding it")
    return None


def _write_checkpoint(
    path: Path,
    *,
    grid_id: str,
    months_list: list[str],
    strip_rows: int,
    masked: bool,
    next_strip: int,
    counts: dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as destination:
            json.dump(
                {
                    "grid_id": grid_id,
                    "months": months_list,
                    "strip_rows": strip_rows,
                    "masked": masked,
                    "next_strip": next_strip,
                    "counts": counts,
                },
                destination,
            )
            destination.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def compute_counter(
    months_list: list[str],
    grid: GridSpec,
    *,
    strip_rows: int = 1024,
    land_mask: np.ndarray | None = None,
    resume: bool = True,
) -> Path:
    """Write and return the cumulative converted-area time series."""
    if type(strip_rows) is not int or strip_rows <= 0 or strip_rows % STRIP_ALIGNMENT != 0:
        raise ValueError(
            f"strip_rows={strip_rows!r} must be a positive multiple of "
            f"STRIP_ALIGNMENT={STRIP_ALIGNMENT}"
        )

    grid_shape = (grid.height, grid.width)
    if land_mask is not None and (
        not isinstance(land_mask, np.ndarray)
        or land_mask.dtype != np.bool_
        or land_mask.shape != grid_shape
    ):
        raise ValueError(f"land_mask must be a boolean array shaped {grid_shape}")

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

    composite_paths: list[Path | None] = []
    for month in months_list:
        path = render.composite_path(month)
        if not path.exists():
            print(f"counter: composite missing for {month}, skipping (streak held)")
            composite_paths.append(None)
        else:
            composite_paths.append(path)

    total_strips = (grid.height + strip_rows - 1) // strip_rows
    converted_pixels = dict.fromkeys(months_list, 0)
    next_strip = 0
    checkpoint_path = config.TIMELAPSE_ROOT / "counter.partial.json"
    if not resume:
        checkpoint_path.unlink(missing_ok=True)
    elif checkpoint_path.exists():
        checkpoint = _load_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            months_list=months_list,
            strip_rows=strip_rows,
            masked=land_mask is not None,
            total_strips=total_strips,
        )
        if checkpoint is not None:
            next_strip, converted_pixels = checkpoint

    for strip_index in range(next_strip, total_strips):
        row0 = strip_index * strip_rows
        rows = min(strip_rows, grid.height - row0)
        window = Window(0, row0, grid.width, rows)
        shape = (rows, grid.width)
        streak = np.zeros(shape, dtype=np.uint8)
        converted = np.zeros(shape, dtype=bool)
        fill = render.FillState(grid, shape=shape)
        baseline_cache: dict[str, np.ndarray] = {}
        land_mask_strip = None if land_mask is None else land_mask[row0 : row0 + rows]

        for month, composite_path in zip(months_list, composite_paths, strict=True):
            if composite_path is None:
                # A data gap is evidence of neither recovery nor continued loss, so
                # the streak is held unchanged instead of being reset or advanced.
                continue

            with rasterio.open(composite_path) as source:
                composite = source.read(1, window=window).astype(np.int16, copy=False)
            fill.update(composite)
            del composite

            calendar_month = month[-2:]
            if calendar_month not in baseline_cache:
                with rasterio.open(baseline_path(calendar_month)) as source:
                    baseline_cache[calendar_month] = source.read(1, window=window).astype(
                        np.int16, copy=False
                    )
            baseline = baseline_cache[calendar_month]

            # Every pixel is in exactly one state: no current evidence, confidently
            # below its baseline, or confidently not below its baseline.
            no_evidence = ~fill.valid | (baseline == grid.nodata)
            below = ~no_evidence & (fill.filled < (baseline - THRESHOLD_EVI))
            not_below = ~no_evidence & ~below

            np.add(streak, 1, out=streak, where=below)
            np.minimum(streak, PERSISTENCE_MONTHS, out=streak)
            streak[not_below] = 0
            converted |= streak >= PERSISTENCE_MONTHS
            if land_mask_strip is None:
                converted_pixels[month] += int(np.count_nonzero(converted))
            else:
                converted_pixels[month] += int(np.count_nonzero(converted & land_mask_strip))
            del no_evidence, below, not_below

        _write_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            months_list=months_list,
            strip_rows=strip_rows,
            masked=land_mask is not None,
            next_strip=strip_index + 1,
            counts=converted_pixels,
        )
        print(f"counter: strip {strip_index + 1}/{total_strips} rows {row0}-{row0 + rows - 1}")

    values = {
        month: round(converted_pixels[month] * 0.0625, 1)
        for month, composite_path in zip(months_list, composite_paths, strict=True)
        if composite_path is not None
    }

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
    checkpoint_path.unlink(missing_ok=True)
    return output_path
