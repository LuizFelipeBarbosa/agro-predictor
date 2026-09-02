"""Build monthly EVI baselines and a cumulative vegetation-loss counter."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.timelapse import render
from agro_predictor.timelapse.grid import GridSpec, national_mask

BASELINE_YEARS = ("2000", "2001", "2002", "2003", "2004")
THRESHOLD_EVI = 1500
PERSISTENCE_MONTHS = 6
COUNTER_LABEL = "Vegetation loss since 2000"
ATTRIBUTION_LABEL = "Vegetation loss by month of first decline"
STRIP_ALIGNMENT = 512


@dataclass(frozen=True)
class CounterOutputs:
    """Paths written by a vegetation-loss counter replay."""

    counter_json: Path
    attribution_json: Path


def pixel_area_km2(grid: GridSpec) -> float:
    """Return the grid pixel area in square kilometres."""
    return abs(grid.transform.a * grid.transform.e) / 1e6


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
    window: list[int] | None,
    total_strips: int,
) -> tuple[int, dict[str, int], dict[str, int]] | None:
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
        and "window" in payload
        and payload.get("window") == window
    )
    if metadata_matches:
        next_strip = payload.get("next_strip")
        counts = payload.get("counts")
        attribution = payload.get("attribution")
        state_is_valid = (
            type(next_strip) is int
            and 0 <= next_strip <= total_strips
            and isinstance(counts, dict)
            and set(counts) == set(months_list)
            and all(type(counts[month]) is int and counts[month] >= 0 for month in months_list)
            and isinstance(attribution, dict)
            and set(attribution) == set(months_list)
            and all(
                type(attribution[month]) is int and attribution[month] >= 0 for month in months_list
            )
        )
        if state_is_valid:
            return (
                next_strip,
                {month: counts[month] for month in months_list},
                {month: attribution[month] for month in months_list},
            )

    print(f"counter: checkpoint {path} does not match this replay; discarding it")
    return None


def _write_checkpoint(
    path: Path,
    *,
    grid_id: str,
    months_list: list[str],
    strip_rows: int,
    masked: bool,
    window: list[int] | None,
    next_strip: int,
    counts: dict[str, int],
    attribution: dict[str, int],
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
                    "window": window,
                    "next_strip": next_strip,
                    "counts": counts,
                    "attribution": attribution,
                },
                destination,
            )
            destination.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _validated_window(window: Window | None, grid: GridSpec) -> tuple[Window, list[int] | None]:
    if window is None:
        return Window(0, 0, grid.width, grid.height), None
    if not isinstance(window, Window):
        raise TypeError("window must be a rasterio Window")

    values = (window.col_off, window.row_off, window.width, window.height)
    try:
        integer_values = tuple(int(value) for value in values)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("window offsets and dimensions must be integers") from error
    if values != integer_values:
        raise ValueError("window offsets and dimensions must be integers")

    col_off, row_off, width, height = integer_values
    if col_off < 0 or row_off < 0 or width <= 0 or height <= 0:
        raise ValueError("window must have non-negative offsets and positive dimensions")
    if col_off + width > grid.width or row_off + height > grid.height:
        raise ValueError(f"window must fit within grid shape {(grid.height, grid.width)}")

    return Window(col_off, row_off, width, height), [col_off, row_off, width, height]


def _resolve_land_mask(
    grid: GridSpec,
    *,
    land_mask: np.ndarray | None,
    mask_to_brazil: bool,
    window: Window,
    is_windowed: bool,
) -> np.ndarray | None:
    grid_shape = (grid.height, grid.width)
    window_shape = (int(window.height), int(window.width))

    if land_mask is not None:
        if not isinstance(land_mask, np.ndarray) or land_mask.dtype != np.bool_:
            raise ValueError("land_mask must be a boolean array")
        if land_mask.shape == grid_shape:
            return land_mask[
                int(window.row_off) : int(window.row_off + window.height),
                int(window.col_off) : int(window.col_off + window.width),
            ]
        if is_windowed and land_mask.shape == window_shape:
            return land_mask
        expected = f"{grid_shape} or {window_shape}" if is_windowed else str(grid_shape)
        raise ValueError(f"land_mask must be shaped {expected}")

    if not mask_to_brazil:
        return None

    brazil_mask = national_mask(grid, 1)
    if (
        not isinstance(brazil_mask, np.ndarray)
        or brazil_mask.dtype != np.bool_
        or brazil_mask.shape != grid_shape
    ):
        raise ValueError(f"national mask must be a boolean array shaped {grid_shape}")
    return brazil_mask[
        int(window.row_off) : int(window.row_off + window.height),
        int(window.col_off) : int(window.col_off + window.width),
    ]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as destination:
            json.dump(payload, destination)
            destination.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def _attribution_payload(
    attributed_pixels: dict[str, int],
    *,
    area_per_pixel: float,
    masked: bool,
) -> dict:
    calendar_year_counts: dict[str, int] = {}
    prodes_year_counts: dict[str, int] = {}
    for month, count in attributed_pixels.items():
        calendar_year, calendar_month = month.split("-")
        calendar_year_counts[calendar_year] = calendar_year_counts.get(calendar_year, 0) + count
        prodes_year = str(int(calendar_year) + (calendar_month >= "08"))
        prodes_year_counts[prodes_year] = prodes_year_counts.get(prodes_year, 0) + count

    return {
        "label": ATTRIBUTION_LABEL,
        "unit": "km²",
        "pixel_area_km2": area_per_pixel,
        "masked": masked,
        "by_month": {
            month: round(count * area_per_pixel, 1) for month, count in attributed_pixels.items()
        },
        "by_calendar_year": {
            year: round(count * area_per_pixel, 1) for year, count in calendar_year_counts.items()
        },
        "by_prodes_year": {
            year: round(count * area_per_pixel, 1) for year, count in prodes_year_counts.items()
        },
    }


def compute_counter(
    months_list: list[str],
    grid: GridSpec,
    *,
    strip_rows: int = 1024,
    land_mask: np.ndarray | None = None,
    mask_to_brazil: bool = True,
    window: Window | None = None,
    output_dir: Path | None = None,
    resume: bool = True,
) -> CounterOutputs:
    """Write cumulative detection and first-decline attribution time series."""
    if type(strip_rows) is not int or strip_rows <= 0 or strip_rows % STRIP_ALIGNMENT != 0:
        raise ValueError(
            f"strip_rows={strip_rows!r} must be a positive multiple of "
            f"STRIP_ALIGNMENT={STRIP_ALIGNMENT}"
        )

    if len(months_list) > np.iinfo(np.uint16).max:
        raise ValueError("months_list is too long for uint16 attribution indices")

    replay_window, checkpoint_window = _validated_window(window, grid)
    effective_mask = _resolve_land_mask(
        grid,
        land_mask=land_mask,
        mask_to_brazil=mask_to_brazil,
        window=replay_window,
        is_windowed=window is not None,
    )
    masked = effective_mask is not None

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

    window_height = int(replay_window.height)
    window_width = int(replay_window.width)
    window_row_off = int(replay_window.row_off)
    window_col_off = int(replay_window.col_off)
    total_strips = (window_height + strip_rows - 1) // strip_rows
    converted_pixels = dict.fromkeys(months_list, 0)
    attributed_pixels = dict.fromkeys(months_list, 0)
    next_strip = 0
    output_dir = config.TIMELAPSE_ROOT if output_dir is None else output_dir
    checkpoint_path = output_dir / "counter.partial.json"
    if not resume:
        checkpoint_path.unlink(missing_ok=True)
    elif checkpoint_path.exists():
        checkpoint = _load_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            months_list=months_list,
            strip_rows=strip_rows,
            masked=masked,
            window=checkpoint_window,
            total_strips=total_strips,
        )
        if checkpoint is not None:
            next_strip, converted_pixels, attributed_pixels = checkpoint

    for strip_index in range(next_strip, total_strips):
        relative_row0 = strip_index * strip_rows
        row0 = window_row_off + relative_row0
        rows = min(strip_rows, window_height - relative_row0)
        read_window = Window(window_col_off, row0, window_width, rows)
        shape = (rows, window_width)
        streak = np.zeros(shape, dtype=np.uint8)
        converted = np.zeros(shape, dtype=bool)
        first_below = np.zeros(shape, dtype=np.uint16)
        converted_month = np.zeros(shape, dtype=np.uint16)
        fill = render.FillState(grid, shape=shape)
        baseline_cache: dict[str, np.ndarray] = {}
        mask_strip = (
            None if effective_mask is None else effective_mask[relative_row0 : relative_row0 + rows]
        )

        for month_index, (month, composite_path) in enumerate(
            zip(months_list, composite_paths, strict=True), start=1
        ):
            if composite_path is None:
                # A data gap is evidence of neither recovery nor continued loss, so
                # the streak is held unchanged instead of being reset or advanced.
                continue

            with rasterio.open(composite_path) as source:
                composite = source.read(1, window=read_window).astype(np.int16, copy=False)
            fill.update(composite)
            del composite

            calendar_month = month[-2:]
            if calendar_month not in baseline_cache:
                with rasterio.open(baseline_path(calendar_month)) as source:
                    baseline_cache[calendar_month] = source.read(1, window=read_window).astype(
                        np.int16, copy=False
                    )
            baseline = baseline_cache[calendar_month]

            # Every pixel is in exactly one state: no current evidence, confidently
            # below its baseline, or confidently not below its baseline.
            no_evidence = ~fill.valid | (baseline == grid.nodata)
            if mask_strip is not None:
                no_evidence |= ~mask_strip
            below = ~no_evidence & (fill.filled < (baseline - THRESHOLD_EVI))
            not_below = ~no_evidence & ~below

            first_below[below & (streak == 0)] = month_index
            np.add(streak, 1, out=streak, where=below)
            np.minimum(streak, PERSISTENCE_MONTHS, out=streak)
            streak[not_below] = 0
            first_below[not_below] = 0
            newly_converted = ~converted & (streak >= PERSISTENCE_MONTHS)
            converted_month[newly_converted] = first_below[newly_converted]
            converted |= newly_converted
            counted_pixels = converted if mask_strip is None else converted & mask_strip
            converted_pixels[month] += int(np.count_nonzero(counted_pixels))
            del no_evidence, below, not_below

        counted_pixels = converted if mask_strip is None else converted & mask_strip
        attribution_counts = np.bincount(
            converted_month[counted_pixels], minlength=len(months_list) + 1
        )
        for month_index, month in enumerate(months_list, start=1):
            attributed_pixels[month] += int(attribution_counts[month_index])

        _write_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            months_list=months_list,
            strip_rows=strip_rows,
            masked=masked,
            window=checkpoint_window,
            next_strip=strip_index + 1,
            counts=converted_pixels,
            attribution=attributed_pixels,
        )
        print(f"counter: strip {strip_index + 1}/{total_strips} rows {row0}-{row0 + rows - 1}")

    area_per_pixel = pixel_area_km2(grid)
    values = {
        month: round(converted_pixels[month] * area_per_pixel, 1)
        for month, composite_path in zip(months_list, composite_paths, strict=True)
        if composite_path is not None
    }

    counter_path = output_dir / "counter.json"
    attribution_path = output_dir / "counter_attribution.json"
    _write_json(counter_path, {"label": COUNTER_LABEL, "unit": "km²", "values": values})
    _write_json(
        attribution_path,
        _attribution_payload(
            attributed_pixels,
            area_per_pixel=area_per_pixel,
            masked=masked,
        ),
    )
    checkpoint_path.unlink(missing_ok=True)
    return CounterOutputs(counter_json=counter_path, attribution_json=attribution_path)
