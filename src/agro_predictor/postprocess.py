"""Post-classification constraints for classified raster tiles."""

import json
import math
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

DEFAULT_MAX_DISTANCE_M = 2000.0
BUILTUP_CODE = 24
FOOTPRINT_YEAR = 2024
_MODIS_PIXEL_SIZE_M = 231.66


def constrain_urban(
    run_dir: Path,
    *,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    builtup_raster: str | Path | None = None,
    footprint_year: int | None = None,
) -> dict:
    """Reclassify Urban pixels far from the MapBiomas built-up footprint."""
    run_dir = Path(run_dir)
    stats = _empty_stats(max_distance_m)
    class_tiles = sorted(
        path
        for path in run_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not path.stem.endswith("_clipped") and "mosaic" not in path.name
    )
    labels = _load_labels(run_dir)
    urban_code = next(
        (code for code, name in enumerate(labels, start=1) if name == "Urban"),
        None,
    )
    if urban_code is None or not class_tiles:
        _write_stats(run_dir, stats)
        return stats

    radius_px = round(float(max_distance_m) / _MODIS_PIXEL_SIZE_M)
    if radius_px < 0:
        raise ValueError("max_distance_m must be non-negative")

    stats["urban_code"] = int(urban_code)
    names_by_code = {code: name for code, name in enumerate(labels, start=1)}

    with ExitStack() as stack:
        builtup_source = None
        for class_path in class_tiles:
            with rasterio.open(class_path) as class_source:
                classes = class_source.read(1)
                class_nodata = class_source.nodata
                tile_crs = class_source.crs
                tile_transform = class_source.transform
                height = class_source.height
                width = class_source.width

            urban_pixels = classes == urban_code
            if class_nodata is not None:
                urban_pixels &= classes != class_nodata

            tile_reclassified = 0
            if np.any(urban_pixels):
                if builtup_source is None:
                    if builtup_raster is None:
                        from agro_predictor.mapbiomas import (
                            MAPBIOMAS_URL,
                            stability_years_for,
                        )

                        url_year = (
                            FOOTPRINT_YEAR
                            if footprint_year is None
                            else stability_years_for(footprint_year)[1]
                        )
                        builtup_raster = MAPBIOMAS_URL.format(year=url_year)
                    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
                    builtup_source = stack.enter_context(rasterio.open(builtup_raster))

                protected = _protected_urban_mask(
                    builtup_source,
                    tile_crs=tile_crs,
                    tile_transform=tile_transform,
                    height=height,
                    width=width,
                    radius_px=radius_px,
                )
                kept = urban_pixels & protected
                candidates = urban_pixels & ~protected
                stats["kept_pixels"] += int(np.count_nonzero(kept))

                candidate_count = int(np.count_nonzero(candidates))
                if candidate_count:
                    probability_path = _probability_path(class_path)
                    if probability_path is None:
                        stats["unresolved_pixels"] += candidate_count
                    else:
                        candidate_indexes, winning_codes = _runner_up_classes(
                            probability_path,
                            candidates,
                            urban_code=urban_code,
                            class_count=len(labels),
                        )
                        tile_reclassified = int(candidate_indexes.size)
                        stats["reclassified_pixels"] += tile_reclassified
                        stats["unresolved_pixels"] += candidate_count - tile_reclassified

                        if tile_reclassified:
                            classes.flat[candidate_indexes] = winning_codes.astype(
                                classes.dtype,
                                copy=False,
                            )
                            with rasterio.open(class_path, "r+") as destination:
                                destination.write(classes, 1)

                            codes, counts = np.unique(winning_codes, return_counts=True)
                            for code, count in zip(codes, counts, strict=True):
                                class_name = names_by_code[int(code)]
                                stats["per_target_class"][class_name] = (
                                    stats["per_target_class"].get(class_name, 0)
                                    + int(count)
                                )

            stats["tiles"].append(
                {"tile": class_path.name, "reclassified": tile_reclassified}
            )

    _write_stats(run_dir, stats)
    return stats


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


def _write_stats(run_dir: Path, stats: dict) -> None:
    (run_dir / "urban_constraint.json").write_text(
        json.dumps(stats, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_labels(run_dir: Path) -> list[str]:
    labels_path = run_dir / "run_labels.json"
    if not labels_path.exists():
        return []
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    return [str(label) for label in payload["labels"]]


def _load_end_year(run_dir: Path) -> int | None:
    labels_path = Path(run_dir) / "run_labels.json"
    if not labels_path.exists():
        return None
    payload = json.loads(labels_path.read_text(encoding="utf-8"))
    end_date = payload.get("end_date")
    return int(end_date[:4]) if end_date is not None else None


def _probability_path(class_path: Path) -> Path | None:
    bayes = class_path.with_name(class_path.name.replace("_class_", "_bayes_", 1))
    if bayes.exists():
        return bayes
    probabilities = class_path.with_name(
        class_path.name.replace("_class_", "_probs_", 1)
    )
    return probabilities if probabilities.exists() else None


def _protected_urban_mask(
    builtup_source,
    *,
    tile_crs,
    tile_transform,
    height: int,
    width: int,
    radius_px: int,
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
    native_builtup = (native == BUILTUP_CODE).astype(np.uint8)
    padded_builtup = np.zeros((padded_height, padded_width), dtype=np.uint8)
    reproject(
        source=native_builtup,
        destination=padded_builtup,
        src_transform=builtup_source.window_transform(native_window),
        src_crs=builtup_source.crs,
        dst_transform=padded_transform,
        dst_crs=tile_crs,
        resampling=Resampling.max,
    )

    dilated = _dilate(padded_builtup.astype(bool), radius_px)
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
    urban_code: int,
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

    urban_index = urban_code - 1
    nonurban_indexes = np.arange(class_count) != urban_index
    if not np.any(nonurban_indexes):
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    nonurban_values = probabilities[nonurban_indexes]
    nonurban_invalid = invalid[nonurban_indexes]
    valid_counts = np.count_nonzero(~nonurban_invalid, axis=0)
    comparable = nonurban_values.astype(np.float64, copy=True)
    comparable[nonurban_invalid] = -np.inf
    maximums = np.max(comparable, axis=0)
    comparable[nonurban_invalid] = np.inf
    minimums = np.min(comparable, axis=0)
    flat = (valid_counts > 1) & (maximums == minimums)
    resolved = ~invalid[urban_index] & (valid_counts > 0) & ~flat

    comparable[nonurban_invalid] = -np.inf
    winning_nonurban_indexes = np.argmax(comparable, axis=0)
    band_indexes = np.flatnonzero(nonurban_indexes)[winning_nonurban_indexes]
    winning_codes = band_indexes + 1
    return candidate_indexes[resolved], winning_codes[resolved]


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Dilate a binary mask with an eight-neighbor kernel."""
    result = mask.astype(bool, copy=True)
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        expanded = np.zeros_like(result)
        for row_offset in range(3):
            for column_offset in range(3):
                expanded |= padded[
                    row_offset : row_offset + result.shape[0],
                    column_offset : column_offset + result.shape[1],
                ]
        result = expanded
    return result
