"""Build monthly EVI baselines and a cumulative vegetation-loss counter."""

import hashlib
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.timelapse import render
from agro_predictor.timelapse.grid import GridSpec, national_mask

log = logging.getLogger(__name__)

BASELINE_YEARS = ("2000", "2001", "2002", "2003", "2004")
THRESHOLD_EVI = 1500
PERSISTENCE_MONTHS = 6
COUNTER_LABEL = "Vegetation loss since 2000"
ATTRIBUTION_LABEL = "Vegetation loss by month of first decline"
STRIP_ALIGNMENT = 512
_POPCOUNT_TABLE = np.array(
    [bin(value).count("1") for value in range(65536)],  # noqa: FURB161 -- specified construction
    dtype=np.uint8,
)
_POPCOUNT_TABLE.setflags(write=False)


@dataclass(frozen=True)
class DetectorParams:
    """Parameters controlling vegetation-loss detection and persistence."""

    version: str = "v1"
    baseline_stat: str = "mean"
    threshold_abs: int = 1500
    mad_k: float = 3.0
    fraction: float = 0.65
    persistence_m: int = 6
    persistence_n: int = 6
    demean_block_px: int = 0
    recovery_months: int = 0
    recovery_m: int = 0
    recovery_green_fraction: float = 0.85

    def __post_init__(self) -> None:
        if self.version not in {"v1", "v2"}:
            raise ValueError("version must be 'v1' or 'v2'")
        if self.baseline_stat not in {"mean", "loyo", "p75"}:
            raise ValueError("baseline_stat must be 'mean', 'loyo', or 'p75'")
        if type(self.persistence_n) is not int or not 1 <= self.persistence_n <= 16:
            raise ValueError("persistence_n must be a positive int no greater than 16")
        if (
            type(self.persistence_m) is not int
            or self.persistence_m <= 0
            or self.persistence_m > self.persistence_n
        ):
            raise ValueError("persistence_m must be a positive int no greater than persistence_n")
        if self.recovery_m > self.recovery_months:
            raise ValueError("recovery_m must be no greater than recovery_months")
        if self.demean_block_px % 64 != 0:
            raise ValueError("demean_block_px must be a multiple of 64")

    def detector_id(self) -> str:
        """Return the canonical name or stable hash for this detector configuration."""
        if (
            self.version == "v1"
            and self.threshold_abs == 1500
            and self.persistence_m == 6
            and self.persistence_n == 6
        ):
            return "v1"

        encoded = json.dumps(sorted(asdict(self).items()), separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:12]

    @classmethod
    def from_json(cls, text: str) -> "DetectorParams":
        """Parse and type-coerce a JSON object into detector parameters."""
        try:
            values = json.loads(text)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"detector params must be a JSON object: {error}") from error
        if not isinstance(values, dict):
            raise ValueError("detector params must be a JSON object")  # noqa: TRY004

        parameter_types = {field.name: field.type for field in fields(cls)}
        for key in values:
            if key not in parameter_types:
                raise ValueError(f"unknown detector parameter {key!r}")

        coerced = {}
        for key, value in values.items():
            expected_type = cast(type[int] | type[float] | type[str], parameter_types[key])
            if expected_type is int and isinstance(value, bool):
                raise ValueError(f"detector parameter {key!r} must be an int, not bool")
            try:
                coerced[key] = expected_type(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"detector parameter {key!r} must be coercible to {expected_type.__name__}"
                ) from error
        return cls(**cast(dict[str, Any], coerced))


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


def _baseline_stat_path(calendar_month: str, suffix: str) -> Path:
    return config.TIMELAPSE_ROOT / "baseline" / f"{calendar_month}_{suffix}.tif"


def _baseline_profile(grid: GridSpec, *, dtype: str, nodata: int | None) -> dict:
    return {
        "driver": "GTiff",
        "dtype": dtype,
        "count": 1,
        "width": grid.width,
        "height": grid.height,
        "crs": CRS.from_wkt(grid.crs_wkt),
        "transform": grid.transform,
        "nodata": nodata,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


def _stack_statistics(
    values: np.ndarray,
    nodata: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return valid count, mean, MAD, and p75 arrays for a stack with nodata values.

    The input has shape ``(layers, rows, columns)``. Counts are ``uint8`` and
    the other outputs are ``float32``. Mean is NaN for empty pixels, while MAD
    and p75 are NaN for pixels with fewer than two valid layers.
    """
    values = values.astype(np.float32, copy=False)
    valid = values != nodata
    count = np.count_nonzero(valid, axis=0).astype(np.uint8)
    safe_count = np.maximum(count, 1)

    mean = np.sum(values, axis=0, dtype=np.float32, where=valid)
    np.divide(mean, safe_count, out=mean)
    mean[count == 0] = np.nan

    np.logical_not(valid, out=valid)
    values[valid] = np.inf
    del valid
    sorted_values = np.sort(values, axis=0)

    median_lo = safe_count - 1
    median_lo //= 2
    median_hi = count // 2
    median = np.take_along_axis(sorted_values, median_lo[None], axis=0)[0]
    median_upper = np.take_along_axis(sorted_values, median_hi[None], axis=0)[0]
    np.add(median, median_upper, out=median)
    median *= np.float32(0.5)
    median[count == 0] = 0
    del median_upper

    position = count.astype(np.float32)
    position -= 1
    np.maximum(position, 0, out=position)
    position *= np.float32(0.75)
    p75_lo = np.floor(position).astype(np.uint8)
    fraction = position - p75_lo
    last_valid = safe_count - 1
    p75_hi = p75_lo.copy()
    p75_hi += 1
    np.minimum(p75_hi, last_valid, out=p75_hi)
    p75 = np.take_along_axis(sorted_values, p75_lo[None], axis=0)[0]
    p75_upper = np.take_along_axis(sorted_values, p75_hi[None], axis=0)[0]
    no_values = count == 0
    p75[no_values] = 0
    p75_upper[no_values] = 0
    np.subtract(p75_upper, p75, out=p75_upper)
    p75_upper *= fraction
    np.add(p75, p75_upper, out=p75)
    p75[count < 2] = np.nan
    del fraction, last_valid, no_values, p75_hi, p75_lo, p75_upper, position, safe_count
    del sorted_values

    deviations = np.empty_like(values)
    np.subtract(values, median[None], out=deviations)
    np.abs(deviations, out=deviations)
    del median, values
    deviations.sort(axis=0)
    mad = np.take_along_axis(deviations, median_lo[None], axis=0)[0]
    mad_upper = np.take_along_axis(deviations, median_hi[None], axis=0)[0]
    np.add(mad, mad_upper, out=mad)
    mad *= np.float32(0.5)
    mad[count < 2] = np.nan

    return count, mean, mad, p75


def _write_baseline_month(
    calendar_month: str,
    source_paths: list[Path],
    grid: GridSpec,
) -> None:
    outputs = {
        "mean": (baseline_path(calendar_month), "int16", grid.nodata),
        "n": (_baseline_stat_path(calendar_month, "n"), "uint8", None),
        "mad": (_baseline_stat_path(calendar_month, "mad"), "int16", grid.nodata),
        "p75": (_baseline_stat_path(calendar_month, "p75"), "int16", grid.nodata),
    }
    temporary_paths = {
        name: path.with_suffix(path.suffix + ".tmp")
        for name, (path, _dtype, _nodata) in outputs.items()
    }
    for path, _dtype, _nodata in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with ExitStack() as stack:
            sources = [stack.enter_context(rasterio.open(path)) for path in source_paths]
            destinations = {
                name: stack.enter_context(
                    rasterio.open(
                        temporary_paths[name],
                        "w",
                        **_baseline_profile(grid, dtype=dtype, nodata=nodata),
                    )
                )
                for name, (_path, dtype, nodata) in outputs.items()
            }

            for row0 in range(0, grid.height, 1024):
                rows = min(1024, grid.height - row0)
                read_window = Window(0, row0, grid.width, rows)
                stack_values = np.empty((len(sources), rows, grid.width), dtype=np.float32)
                for index, source in enumerate(sources):
                    stack_values[index] = source.read(1, window=read_window)
                counts, mean, mad, p75 = _stack_statistics(stack_values, grid.nodata)

                mean_output = np.full((rows, grid.width), grid.nodata, dtype=np.int16)
                has_mean = counts > 0
                mean_output[has_mean] = np.rint(mean[has_mean]).astype(np.int16)
                dispersion_output = np.full((rows, grid.width), grid.nodata, dtype=np.int16)
                p75_output = dispersion_output.copy()
                has_dispersion = counts >= 2
                dispersion_output[has_dispersion] = np.rint(mad[has_dispersion]).astype(np.int16)
                p75_output[has_dispersion] = np.rint(p75[has_dispersion]).astype(np.int16)

                destinations["mean"].write(mean_output, 1, window=read_window)
                destinations["n"].write(counts, 1, window=read_window)
                destinations["mad"].write(dispersion_output, 1, window=read_window)
                destinations["p75"].write(p75_output, 1, window=read_window)

        for name, (path, _dtype, _nodata) in outputs.items():
            os.replace(temporary_paths[name], path)
    except Exception:
        for temporary_path in temporary_paths.values():
            temporary_path.unlink(missing_ok=True)
        raise


def build_baseline(grid: GridSpec) -> None:
    """Build valid-pixel baseline statistics for each calendar month."""
    for month_number in range(1, 13):
        calendar_month = f"{month_number:02d}"
        source_paths = []

        for year in BASELINE_YEARS:
            month = f"{year}-{calendar_month}"
            path = render.composite_path(month)
            if not path.exists():
                log.info(f"baseline {calendar_month}: no composite for {month}, skipping")
                continue
            source_paths.append(path)

        if not source_paths:
            raise ValueError(
                f"Cannot build baseline for calendar month {calendar_month}: "
                f"no composites found for baseline years {BASELINE_YEARS[0]}-"
                f"{BASELINE_YEARS[-1]}"
            )
        _write_baseline_month(calendar_month, source_paths, grid)


def _load_checkpoint(
    path: Path,
    *,
    grid_id: str,
    detector_id: str,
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
        log.warning(f"counter: checkpoint {path} is unreadable; discarding it")
        return None

    metadata_matches = (
        isinstance(payload, dict)
        and payload.get("grid_id") == grid_id
        and payload.get("detector_id") == detector_id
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

    log.warning(f"counter: checkpoint {path} does not match this replay; discarding it")
    return None


def _write_checkpoint(
    path: Path,
    *,
    grid_id: str,
    detector_id: str,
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
                    "detector_id": detector_id,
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


@dataclass
class _StripState:
    nodata: int
    converted: np.ndarray
    first_below: np.ndarray
    converted_month: np.ndarray
    streak: np.ndarray | None = None
    fill: render.FillState | None = None
    persist_mask: np.ndarray | None = None
    persist_count: np.ndarray | None = None
    recovery_countdown: np.ndarray | None = None
    recovery_tally: np.ndarray | None = None


def _update_v1(
    state: _StripState,
    composite: np.ndarray,
    baseline: np.ndarray,
    month_index: int,
    params: DetectorParams,
) -> None:
    """Apply the original consecutive-filled-month detector to one strip month."""
    assert state.fill is not None
    assert state.streak is not None

    state.fill.update(composite)
    no_evidence = ~state.fill.valid | (baseline == state.nodata)
    below = ~no_evidence & (state.fill.filled < (baseline - params.threshold_abs))
    not_below = ~no_evidence & ~below

    state.first_below[below & (state.streak == 0)] = month_index
    np.add(state.streak, 1, out=state.streak, where=below)
    np.minimum(state.streak, params.persistence_n, out=state.streak)
    state.streak[not_below] = 0
    state.first_below[not_below] = 0
    newly_converted = (state.converted == 0) & (state.streak >= params.persistence_m)
    state.converted_month[newly_converted] = state.first_below[newly_converted]
    state.converted[newly_converted] = 2


def _regional_block_median(
    anomaly: np.ndarray,
    reference: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Broadcast robust block anomaly medians across a strip."""
    rows, columns = anomaly.shape
    block_rows = (rows + block_size - 1) // block_size
    block_columns = (columns + block_size - 1) // block_size
    medians = np.full((block_rows, block_columns), np.nan, dtype=float)

    for block_row in range(block_rows):
        row_start = block_row * block_size
        row_end = min(row_start + block_size, rows)
        for block_column in range(block_columns):
            column_start = block_column * block_size
            column_end = min(column_start + block_size, columns)
            decimated_reference = reference[row_start:row_end:8, column_start:column_end:8]
            if np.count_nonzero(decimated_reference) < 16:
                continue
            decimated_anomaly = anomaly[row_start:row_end:8, column_start:column_end:8]
            medians[block_row, block_column] = np.median(decimated_anomaly[decimated_reference])

    defined = ~np.isnan(medians)
    fallback = float(np.median(medians[defined])) if np.any(defined) else 0.0
    medians[~defined] = fallback
    return np.repeat(np.repeat(medians, block_size, axis=0), block_size, axis=1)[:rows, :columns]


def _advance_recovery(
    state: _StripState,
    was_provisional: np.ndarray,
    observed: np.ndarray,
    below: np.ndarray,
    composite_float: np.ndarray,
    base: np.ndarray,
    params: DetectorParams,
) -> np.ndarray:
    """Advance existing provisional pixels and return those whose window expired."""
    assert state.recovery_countdown is not None
    assert state.recovery_tally is not None

    advancing = was_provisional & observed
    decrementing = advancing & (state.recovery_countdown > 0)
    state.recovery_countdown[decrementing] -= 1
    green = advancing & ~below & (composite_float >= params.recovery_green_fraction * base)
    state.recovery_tally[green] += 1
    return advancing & (state.recovery_countdown == 0)


def _update_v2(
    state: _StripState,
    composite: np.ndarray,
    stat_strips: dict[str, np.ndarray],
    month: str,
    month_index: int,
    params: DetectorParams,
) -> None:
    """Apply the robust observed-month detector to one strip month."""
    assert state.persist_mask is not None
    assert state.persist_count is not None

    was_provisional = state.converted == 1 if params.recovery_months > 0 else None
    observed = composite != state.nodata
    mean_strip = stat_strips["mean"]
    n_strip = stat_strips["n"]
    if params.baseline_stat == "p75":
        base = stat_strips["p75"]
        base_is_nodata = base == state.nodata
    elif params.baseline_stat == "loyo":
        base = mean_strip.astype(float)
        base_is_nodata = mean_strip == state.nodata
        if month[:4] in BASELINE_YEARS:
            use_loyo = observed & (n_strip >= 2) & ~base_is_nodata
            base[use_loyo] = (
                mean_strip[use_loyo].astype(float) * n_strip[use_loyo] - composite[use_loyo]
            ) / (n_strip[use_loyo] - 1)
    else:
        base = mean_strip
        base_is_nodata = base == state.nodata

    mad_strip = stat_strips["mad"]
    mad_effective = np.where(mad_strip == state.nodata, 0, mad_strip).astype(float)
    threshold = np.maximum(float(params.threshold_abs), params.mad_k * mad_effective)
    composite_float = composite.astype(float)
    no_evidence = ~observed | base_is_nodata
    if params.demean_block_px > 0:
        anomaly = composite_float - base
        prior_below_count = _POPCOUNT_TABLE[state.persist_mask]
        reference = observed & ~no_evidence & (state.persist_mask == 0) & (prior_below_count == 0)
        block_median = _regional_block_median(anomaly, reference, params.demean_block_px)
        dev = -(anomaly - block_median)
        below = observed & (dev > threshold)
    else:
        below = observed & ((base - composite_float) > threshold)
    if params.fraction > 0:
        below &= composite_float < params.fraction * base
    below &= ~no_evidence

    shifted = ((state.persist_mask << 1) | below.astype(np.uint16)) & (
        (1 << params.persistence_n) - 1
    )
    state.persist_mask[observed] = shifted[observed]
    np.add(state.persist_count, 1, out=state.persist_count, where=observed)
    np.minimum(state.persist_count, params.persistence_n, out=state.persist_count)
    below_count = _POPCOUNT_TABLE[state.persist_mask]

    # Attribution tracks the first surviving below observation in the current
    # persistence window, rather than reconstructing every observed-month index.
    state.first_below[below & (state.first_below == 0)] = month_index
    clear_first = observed & ~below & (below_count == 0)
    state.first_below[clear_first] = 0

    expired = None
    if was_provisional is not None:
        expired = _advance_recovery(
            state,
            was_provisional,
            observed,
            below,
            composite_float,
            base,
            params,
        )

    newly_reaching_threshold = (
        (state.converted == 0)
        & (state.persist_count >= params.persistence_n)
        & (below_count >= params.persistence_m)
    )
    if params.recovery_months == 0:
        state.converted_month[newly_reaching_threshold] = state.first_below[
            newly_reaching_threshold
        ]
        state.converted[newly_reaching_threshold] = 2
        return

    assert expired is not None
    assert state.recovery_countdown is not None
    assert state.recovery_tally is not None
    state.converted[newly_reaching_threshold] = 1
    state.converted_month[newly_reaching_threshold] = 0
    state.recovery_countdown[newly_reaching_threshold] = params.recovery_months
    state.recovery_tally[newly_reaching_threshold] = 0

    reverting = expired & (state.recovery_tally >= params.recovery_m)
    confirming = expired & ~reverting
    state.converted[reverting] = 0
    state.first_below[reverting] = 0
    state.persist_mask[reverting] = 0
    state.persist_count[reverting] = 0
    state.recovery_countdown[reverting] = 0
    state.recovery_tally[reverting] = 0
    state.converted[confirming] = 2
    state.converted_month[confirming] = state.first_below[confirming]


def _read_baseline_strips(
    calendar_month: str,
    read_window: Window,
    params: DetectorParams,
) -> dict[str, np.ndarray]:
    paths = {"mean": baseline_path(calendar_month)}
    if params.version == "v2":
        paths["n"] = _baseline_stat_path(calendar_month, "n")
        paths["mad"] = _baseline_stat_path(calendar_month, "mad")
        if params.baseline_stat == "p75":
            paths["p75"] = _baseline_stat_path(calendar_month, "p75")

    stat_strips = {}
    for name, path in paths.items():
        with rasterio.open(path) as source:
            dtype = np.uint8 if name == "n" else np.int16
            stat_strips[name] = source.read(1, window=read_window).astype(dtype, copy=False)
    return stat_strips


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
    detector: DetectorParams | None = None,
) -> CounterOutputs:
    """Write cumulative detection and first-decline attribution time series."""
    detector = DetectorParams() if detector is None else detector
    if type(strip_rows) is not int or strip_rows <= 0 or strip_rows % STRIP_ALIGNMENT != 0:
        raise ValueError(
            f"strip_rows={strip_rows!r} must be a positive multiple of "
            f"STRIP_ALIGNMENT={STRIP_ALIGNMENT}"
        )

    if len(months_list) > np.iinfo(np.uint16).max:
        raise ValueError("months_list is too long for uint16 attribution indices")

    detector_id = detector.detector_id()
    replay_window, checkpoint_window = _validated_window(window, grid)
    effective_mask = _resolve_land_mask(
        grid,
        land_mask=land_mask,
        mask_to_brazil=mask_to_brazil,
        window=replay_window,
        is_windowed=window is not None,
    )
    masked = effective_mask is not None
    log.info(f"counter: detector={detector_id} params={detector}")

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
    if detector.version == "v2":
        required_suffixes = ["n", "mad"]
        if detector.baseline_stat == "p75":
            required_suffixes.append("p75")
        missing_stats = [
            _baseline_stat_path(calendar_month, suffix).name
            for calendar_month in (f"{month_number:02d}" for month_number in range(1, 13))
            for suffix in required_suffixes
            if not _baseline_stat_path(calendar_month, suffix).exists()
        ]
        if missing_stats:
            raise ValueError(
                "Missing baseline statistic file(s) "
                f"{', '.join(missing_stats)}; run `timelapse baseline` first"
            )

    composite_paths: list[Path | None] = []
    for month in months_list:
        path = render.composite_path(month)
        if not path.exists():
            log.info(f"counter: composite missing for {month}, skipping (streak held)")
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
    output_dir_is_default = output_dir is None
    output_dir = config.TIMELAPSE_ROOT if output_dir is None else output_dir
    if detector_id != "v1" and output_dir_is_default:
        output_dir = output_dir / detector_id
    checkpoint_path = output_dir / "counter.partial.json"
    if not resume:
        checkpoint_path.unlink(missing_ok=True)
    elif checkpoint_path.exists():
        checkpoint = _load_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            detector_id=detector_id,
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
        state = _StripState(
            nodata=grid.nodata,
            converted=np.zeros(shape, dtype=np.uint8),
            first_below=np.zeros(shape, dtype=np.uint16),
            converted_month=np.zeros(shape, dtype=np.uint16),
        )
        if detector.version == "v2":
            state.persist_mask = np.zeros(shape, dtype=np.uint16)
            state.persist_count = np.zeros(shape, dtype=np.uint8)
            state.recovery_countdown = np.zeros(shape, dtype=np.uint8)
            state.recovery_tally = np.zeros(shape, dtype=np.uint8)
        else:
            state.streak = np.zeros(shape, dtype=np.uint8)
            state.fill = render.FillState(grid, shape=shape)
        baseline_cache: dict[str, dict[str, np.ndarray]] = {}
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

            calendar_month = month[-2:]
            if calendar_month not in baseline_cache:
                baseline_cache[calendar_month] = _read_baseline_strips(
                    calendar_month, read_window, detector
                )
            stat_strips = baseline_cache[calendar_month]

            if detector.version == "v2":
                _update_v2(state, composite, stat_strips, month, month_index, detector)
            else:
                _update_v1(state, composite, stat_strips["mean"], month_index, detector)
            confirmed = state.converted == 2
            counted_pixels = confirmed if mask_strip is None else confirmed & mask_strip
            converted_pixels[month] += int(np.count_nonzero(counted_pixels))
            del composite

        confirmed = state.converted == 2
        counted_pixels = confirmed if mask_strip is None else confirmed & mask_strip
        attribution_counts = np.bincount(
            state.converted_month[counted_pixels], minlength=len(months_list) + 1
        )
        for month_index, month in enumerate(months_list, start=1):
            attributed_pixels[month] += int(attribution_counts[month_index])

        _write_checkpoint(
            checkpoint_path,
            grid_id=grid.grid_id,
            detector_id=detector_id,
            months_list=months_list,
            strip_rows=strip_rows,
            masked=masked,
            window=checkpoint_window,
            next_strip=strip_index + 1,
            counts=converted_pixels,
            attribution=attributed_pixels,
        )
        log.info(f"counter: strip {strip_index + 1}/{total_strips} rows {row0}-{row0 + rows - 1}")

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
