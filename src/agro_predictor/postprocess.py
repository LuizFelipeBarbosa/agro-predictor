"""Post-classification constraints for classified raster tiles."""

import json
import math
import os
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from agro_predictor import config, geo, runs

DEFAULT_MAX_DISTANCE_M = 2000.0
BUILTUP_CODE = 24
FOOTPRINT_DEFAULTS: dict[str, tuple[frozenset[int], float]] = {
    "Urban": (frozenset({24}), 2000.0),
    "Sugarcane": (frozenset({20}), 5000.0),
    "Coffee": (frozenset({46}), 3000.0),
    "Rice": (frozenset({40}), 3000.0),
}


def default_footprint_year() -> int:
    """Return the newest MapBiomas year for the default crop year."""
    from agro_predictor.mapbiomas import stability_years_for

    return stability_years_for(config.crop_year_end(config.CROP_YEAR_END))[1]


def constrain_urban(
    run_dir: Path,
    *,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    builtup_raster: str | Path | None = None,
    footprint_year: int | None = None,
) -> dict:
    """Reclassify Urban pixels far from the MapBiomas built-up footprint."""
    stats = constrain_to_footprint(
        run_dir,
        class_name="Urban",
        mapbiomas_codes=frozenset({BUILTUP_CODE}),
        max_distance_m=max_distance_m,
        builtup_raster=builtup_raster,
        footprint_year=footprint_year,
        stats_name="urban_constraint.json",
    )
    stats.pop("class_name")
    stats.pop("mapbiomas_codes")
    _write_stats(Path(run_dir), stats, "urban_constraint.json")
    return stats


def constrain_to_footprint(
    run_dir: Path,
    *,
    class_name: str,
    mapbiomas_codes: Iterable[int],
    max_distance_m: float,
    builtup_raster: str | Path | None = None,
    footprint_year: int | None = None,
    stats_name: str | None = None,
) -> dict:
    """Constrain a predicted class to its MapBiomas footprint and distance buffer."""
    run_dir = Path(run_dir)
    stats = _empty_stats(max_distance_m)
    footprint_codes = frozenset(int(code) for code in mapbiomas_codes)
    stats["class_name"] = class_name
    stats["mapbiomas_codes"] = sorted(footprint_codes)
    output_name = stats_name or f"{class_name.lower()}_constraint.json"
    class_tiles = sorted(
        path
        for path in run_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not path.stem.endswith("_clipped") and "mosaic" not in path.name
    )
    labels = _load_labels(run_dir)
    legend = runs.legend_entries(labels)
    target_code = next((entry.code for entry in legend if entry.name == class_name), None)
    if target_code is None or not class_tiles:
        _write_stats(run_dir, stats, output_name)
        return stats

    radius_px = round(float(max_distance_m) / geo.MODIS_PIXEL_SIZE_M)
    if radius_px < 0:
        raise ValueError("max_distance_m must be non-negative")

    stats["urban_code"] = int(target_code)
    names_by_code = {entry.code: entry.name for entry in legend}

    with ExitStack() as stack:
        builtup_source = None
        for class_path in class_tiles:
            builtup_source, tile_stats = _reclassify_tile(
                class_path,
                target_code=target_code,
                codes=footprint_codes,
                class_count=len(labels),
                names_by_code=names_by_code,
                radius_px=radius_px,
                builtup_source=builtup_source,
                builtup_raster=builtup_raster,
                footprint_year=footprint_year,
                stack=stack,
            )
            stats["kept_pixels"] += tile_stats["kept_pixels"]
            stats["reclassified_pixels"] += tile_stats["reclassified_pixels"]
            stats["unresolved_pixels"] += tile_stats["unresolved_pixels"]
            for target_name, count in tile_stats["per_target_class"].items():
                stats["per_target_class"][target_name] = (
                    stats["per_target_class"].get(target_name, 0) + count
                )
            stats["tiles"].append(
                {
                    "tile": class_path.name,
                    "reclassified": tile_stats["reclassified_pixels"],
                }
            )

    _write_stats(run_dir, stats, output_name)
    return stats


def constrain_footprints(
    run_dir: Path,
    *,
    classes: Iterable[str] = ("Urban", "Sugarcane", "Coffee", "Rice"),
    footprint_year: int | None = None,
    overrides: dict[str, tuple[Iterable[int], float]] | None = None,
) -> dict[str, dict]:
    """Constrain several predicted classes to their configured MapBiomas footprints."""
    resolved_overrides = overrides or {}
    results = {}
    for class_name in classes:
        codes, max_distance_m = resolved_overrides.get(
            class_name,
            FOOTPRINT_DEFAULTS[class_name],
        )
        results[class_name] = constrain_to_footprint(
            run_dir,
            class_name=class_name,
            mapbiomas_codes=codes,
            max_distance_m=max_distance_m,
            footprint_year=footprint_year,
        )
    return results


def _reclassify_tile(
    class_path: Path,
    *,
    target_code: int,
    codes: frozenset[int] | set[int],
    class_count: int,
    names_by_code: dict[int, str],
    radius_px: int,
    builtup_source,
    builtup_raster: str | Path | None,
    footprint_year: int | None,
    stack: ExitStack,
) -> tuple[object | None, dict]:
    with rasterio.open(class_path) as class_source:
        classes = class_source.read(1)
        class_nodata = class_source.nodata
        tile_crs = class_source.crs
        tile_transform = class_source.transform
        height = class_source.height
        width = class_source.width

    target_pixels = classes == target_code
    if class_nodata is not None:
        target_pixels &= classes != class_nodata

    tile_stats = {
        "reclassified_pixels": 0,
        "kept_pixels": 0,
        "unresolved_pixels": 0,
        "per_target_class": {},
    }
    if not np.any(target_pixels):
        return builtup_source, tile_stats

    if builtup_source is None:
        if builtup_raster is None:
            from agro_predictor.mapbiomas import MAPBIOMAS_URL, stability_years_for

            url_year = (
                default_footprint_year()
                if footprint_year is None
                else stability_years_for(footprint_year)[1]
            )
            builtup_raster = MAPBIOMAS_URL.format(year=url_year)
        os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        builtup_source = stack.enter_context(rasterio.open(builtup_raster))

    protected = _protected_mask(
        builtup_source,
        tile_crs=tile_crs,
        tile_transform=tile_transform,
        height=height,
        width=width,
        radius_px=radius_px,
        codes=codes,
    )
    kept = target_pixels & protected
    candidates = target_pixels & ~protected
    tile_stats["kept_pixels"] = int(np.count_nonzero(kept))

    candidate_count = int(np.count_nonzero(candidates))
    if not candidate_count:
        return builtup_source, tile_stats

    probability_path = _probability_path(class_path)
    if probability_path is None:
        tile_stats["unresolved_pixels"] = candidate_count
        return builtup_source, tile_stats

    candidate_indexes, winning_codes = _runner_up_classes(
        probability_path,
        candidates,
        excluded_code=target_code,
        class_count=class_count,
    )
    tile_stats["reclassified_pixels"] = int(candidate_indexes.size)
    tile_stats["unresolved_pixels"] = candidate_count - tile_stats["reclassified_pixels"]
    if not tile_stats["reclassified_pixels"]:
        return builtup_source, tile_stats

    classes.flat[candidate_indexes] = winning_codes.astype(classes.dtype, copy=False)
    with rasterio.open(class_path, "r+") as destination:
        destination.write(classes, 1)

    codes, counts = np.unique(winning_codes, return_counts=True)
    for code, count in zip(codes, counts, strict=True):
        tile_stats["per_target_class"][names_by_code[int(code)]] = int(count)
    return builtup_source, tile_stats


def _empty_stats(max_distance_m: float) -> dict:
    return {
        "urban_code": None,
        "max_distance_m": float(max_distance_m),
        "reclassified_pixels": 0,
        "kept_pixels": 0,
        "unresolved_pixels": 0,
        "per_target_class": {},
        "tiles": [],
    }


def _write_stats(run_dir: Path, stats: dict, stats_name: str) -> None:
    (run_dir / stats_name).write_text(
        json.dumps(stats, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_labels(run_dir: Path) -> list[str]:
    labels_path = run_dir / "run_labels.json"
    if not labels_path.exists():
        return []
    return [entry.name for entry in runs.load_manifest(run_dir).legend]


def _load_end_year(run_dir: Path) -> int | None:
    run_dir = Path(run_dir)
    labels_path = run_dir / "run_labels.json"
    if not labels_path.exists():
        return None
    end_date = runs.load_manifest(run_dir).end_date
    return config.crop_year_end(end_date) if end_date is not None else None


def _probability_path(class_path: Path) -> Path | None:
    bayes = class_path.with_name(class_path.name.replace("_class_", "_bayes_", 1))
    if bayes.exists():
        return bayes
    probabilities = class_path.with_name(class_path.name.replace("_class_", "_probs_", 1))
    return probabilities if probabilities.exists() else None


def _protected_mask(
    builtup_source,
    *,
    tile_crs,
    tile_transform,
    height: int,
    width: int,
    radius_px: int,
    codes: frozenset[int] | set[int],
) -> np.ndarray:
    padded_transform = tile_transform * rasterio.Affine.translation(
        -radius_px,
        -radius_px,
    )
    padded_height = height + 2 * radius_px
    padded_width = width + 2 * radius_px
    corners = [
        padded_transform * (0, 0),
        padded_transform * (padded_width, 0),
        padded_transform * (0, padded_height),
        padded_transform * (padded_width, padded_height),
    ]
    xs, ys = zip(*corners, strict=True)
    padded_bounds = (min(xs), min(ys), max(xs), max(ys))
    geographic_bounds = transform_bounds(
        tile_crs,
        "EPSG:4326",
        *padded_bounds,
    )

    native_window = _outward_window(
        from_bounds(*geographic_bounds, transform=builtup_source.transform)
    )
    native = builtup_source.read(
        1,
        window=native_window,
        boundless=True,
        fill_value=0,
    )
    native_footprint = np.isin(native, tuple(codes)).astype(np.uint8)
    padded_footprint = np.zeros((padded_height, padded_width), dtype=np.uint8)
    reproject(
        source=native_footprint,
        destination=padded_footprint,
        src_transform=builtup_source.window_transform(native_window),
        src_crs=builtup_source.crs,
        dst_transform=padded_transform,
        dst_crs=tile_crs,
        resampling=Resampling.max,
    )

    dilated = _dilate(padded_footprint.astype(bool), radius_px)
    return dilated[
        radius_px : radius_px + height,
        radius_px : radius_px + width,
    ]


def _outward_window(window: Window) -> Window:
    col_start = math.floor(window.col_off)
    row_start = math.floor(window.row_off)
    col_stop = math.ceil(window.col_off + window.width)
    row_stop = math.ceil(window.row_off + window.height)
    return Window(
        col_start,
        row_start,
        col_stop - col_start,
        row_stop - row_start,
    )


def _runner_up_classes(
    probability_path: Path,
    candidates: np.ndarray,
    *,
    excluded_code: int,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    candidate_indexes = np.flatnonzero(candidates)
    with rasterio.open(probability_path) as source:
        if (
            source.height != candidates.shape[0]
            or source.width != candidates.shape[1]
            or source.count != class_count
        ):
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        probabilities = source.read()[:, candidates]
        probability_nodata = source.nodata

    invalid = np.zeros(probabilities.shape, dtype=bool)
    if np.issubdtype(probabilities.dtype, np.floating):
        invalid |= ~np.isfinite(probabilities)
    if probability_nodata is not None:
        if np.isnan(probability_nodata):
            invalid |= np.isnan(probabilities)
        else:
            invalid |= probabilities == probability_nodata

    excluded_index = excluded_code - 1
    included_indexes = np.arange(class_count) != excluded_index
    if not np.any(included_indexes):
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    included_values = probabilities[included_indexes]
    included_invalid = invalid[included_indexes]
    valid_counts = np.count_nonzero(~included_invalid, axis=0)
    comparable = included_values.astype(np.float64, copy=True)
    comparable[included_invalid] = -np.inf
    maximums = np.max(comparable, axis=0)
    comparable[included_invalid] = np.inf
    minimums = np.min(comparable, axis=0)
    flat = (valid_counts > 1) & (maximums == minimums)
    resolved = ~invalid[excluded_index] & (valid_counts > 0) & ~flat

    comparable[included_invalid] = -np.inf
    winning_included_indexes = np.argmax(comparable, axis=0)
    band_indexes = np.flatnonzero(included_indexes)[winning_included_indexes]
    winning_codes = band_indexes + 1
    return candidate_indexes[resolved], winning_codes[resolved]


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Dilate a binary mask with an eight-neighbor kernel."""
    result = mask.astype(bool, copy=True)
    if iterations <= 0:
        return result

    height, width = result.shape
    padded = np.pad(result, iterations, mode="constant", constant_values=False)
    row_dilated = np.zeros((height + 2 * iterations, width), dtype=bool)
    for column_offset in range(2 * iterations + 1):
        row_dilated |= padded[:, column_offset : column_offset + width]

    expanded = np.zeros_like(result)
    for row_offset in range(2 * iterations + 1):
        expanded |= row_dilated[row_offset : row_offset + height]
    return expanded
