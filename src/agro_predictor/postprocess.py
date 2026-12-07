"""Post-classification constraints for classified raster tiles."""

import json
import math
import os
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import NotRequired, TypedDict

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from agro_predictor import config, geo, runs
from agro_predictor.mapbiomas import MAPBIOMAS_URL, class_map_for_state
from agro_predictor.roi import fetch_state_boundary

DEFAULT_MAX_DISTANCE_M = 2000.0
BUILTUP_CODE = 24
_PRIOR_FLOOR = 1e-4
DEFAULT_MAPBIOMAS_BENCHMARK = config.PROJECT_ROOT / "benchmarks" / "mapbiomas_state_series.json"
_BENCHMARK_CLASS_GROUPS: dict[str, tuple[str, ...]] = {
    "Forest": ("Forest", "Mangrove", "Floodable_Forest"),
    "Cerrado": ("Cerrado",),
    "Grassland": ("Grassland",),
    "Pasture": ("Pasture",),
    "Planted_Forest": ("Planted_Forest",),
    "Wetland": ("Wetland",),
    "Water": ("Water",),
    "Soybean": ("Soybean",),
    "Sugarcane": ("Sugarcane",),
    "Rice": ("Rice",),
    "Coffee": ("Coffee",),
    "Urban": ("Urban",),
    "Bare": ("Beach_Dune", "Other_Nonvegetated", "Rocky"),
}
_OPTIONAL_BENCHMARK_GROUPS: dict[str, tuple[str, ...]] = {
    "Other_Crop": ("Other_Temporary_Crop",),
}
FOOTPRINT_DEFAULTS: dict[str, tuple[frozenset[int], float]] = {
    "Urban": (frozenset({24}), 2000.0),
    "Sugarcane": (frozenset({20}), 2000.0),
    "Coffee": (frozenset({46}), 1000.0),
    "Rice": (frozenset({40}), 3000.0),
}


class _PriorTileStats(TypedDict):
    pixels_changed: int
    changes: dict[str, int]


class _PriorStats(TypedDict):
    tau: float
    prior: dict[str, float]
    floor: float
    pixels_changed: int
    changes: dict[str, int]
    per_tile: dict[str, _PriorTileStats]


class _FootprintTileRecord(TypedDict):
    tile: str
    reclassified: int


class _FootprintTileStats(TypedDict):
    reclassified_pixels: int
    kept_pixels: int
    unresolved_pixels: int
    per_target_class: dict[str, int]


class _FootprintStats(TypedDict):
    urban_code: int | None
    max_distance_m: float
    reclassified_pixels: int
    kept_pixels: int
    unresolved_pixels: int
    per_target_class: dict[str, int]
    tiles: list[_FootprintTileRecord]
    class_name: NotRequired[str]
    mapbiomas_codes: NotRequired[list[int]]


def default_footprint_year() -> int:
    """Return the newest MapBiomas year for the default crop year."""
    from agro_predictor.mapbiomas import stability_years_for

    return stability_years_for(config.crop_year_end(config.CROP_YEAR_END))[1]


def benchmark_state_prior(
    uf: str,
    year: int,
    *,
    benchmark_path: Path = DEFAULT_MAPBIOMAS_BENCHMARK,
    extra_classes: Iterable[str] = (),
) -> dict[str, float]:
    """Return exact full-resolution MapBiomas class shares from the local benchmark JSON.

    Returns an empty dict when the benchmark file does not cover ``(uf, year)``.
    """
    benchmark_path = Path(benchmark_path)
    if not benchmark_path.is_file():
        return {}
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    series = payload.get("series", {})
    uf_key = uf.upper()
    year_key = str(year)

    groups = dict(_BENCHMARK_CLASS_GROUPS)
    for class_name in sorted(set(extra_classes)):
        if class_name in _OPTIONAL_BENCHMARK_GROUPS:
            groups[class_name] = _OPTIONAL_BENCHMARK_GROUPS[class_name]

    areas: dict[str, float] = {}
    for class_name, source_keys in groups.items():
        value = sum(
            float(series.get(source_key, {}).get(uf_key, {}).get(year_key, 0.0))
            for source_key in source_keys
        )
        if value > 0.0:
            areas[class_name] = value

    total = sum(areas.values())
    if total <= 0.0:
        return {}
    return {class_name: area / total for class_name, area in areas.items()}


def compute_state_prior(
    uf: str,
    year: int,
    *,
    mapbiomas_open=None,
    decimation: int = 16,
    benchmark_path: Path = DEFAULT_MAPBIOMAS_BENCHMARK,
) -> dict[str, float]:
    """Return MapBiomas class shares within a state's boundary.

    Uses exact full-resolution shares from ``benchmarks/mapbiomas_state_series.json``
    when available and ``mapbiomas_open`` is not explicitly supplied; otherwise reads
    the decimated MapBiomas COG.
    """
    if mapbiomas_open is None:
        local_prior = benchmark_state_prior(uf, year, benchmark_path=benchmark_path)
        if local_prior:
            return local_prior
        mapbiomas_open = rasterio.open

    boundary = gpd.read_file(fetch_state_boundary(uf)).to_crs(epsg=4326)
    state_shape = boundary.union_all()
    lon_min, lat_min, lon_max, lat_max = boundary.total_bounds

    with mapbiomas_open(MAPBIOMAS_URL.format(year=year)) as source:
        window = from_bounds(
            lon_min,
            lat_min,
            lon_max,
            lat_max,
            transform=source.transform,
        )
        out_height = max(1, round(window.height / decimation))
        out_width = max(1, round(window.width / decimation))
        land_cover = source.read(
            1,
            window=window,
            out_shape=(out_height, out_width),
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        )
        decimated_transform = source.window_transform(window) * rasterio.Affine.scale(
            window.width / out_width,
            window.height / out_height,
        )

    inside_state = geometry_mask(
        [state_shape],
        out_shape=land_cover.shape,
        transform=decimated_transform,
        invert=True,
    )
    class_map = class_map_for_state(uf)
    counts: dict[str, int] = {}
    codes, code_counts = np.unique(land_cover[inside_state], return_counts=True)
    for code, count in zip(codes, code_counts, strict=True):
        class_name = class_map.get(int(code))
        if class_name is not None:
            counts[class_name] = counts.get(class_name, 0) + int(count)

    total = sum(counts.values())
    if total == 0:
        return {}
    return {class_name: count / total for class_name, count in counts.items()}


def apply_class_prior(
    run_dir: Path,
    *,
    prior: dict[str, float],
    tau: float,
    floor: float = _PRIOR_FLOOR,
) -> _PriorStats:
    """Reclassify run tiles after weighting probabilities by class prevalence."""
    run_dir = Path(run_dir)
    legend = runs.legend_entries(_load_labels(run_dir))
    class_count = len(legend)
    effective_prior = {
        entry.name: max(float(prior.get(entry.name, floor)), floor) for entry in legend
    }
    stats: _PriorStats = {
        "tau": tau,
        "prior": effective_prior,
        "floor": floor,
        "pixels_changed": 0,
        "changes": {},
        "per_tile": {},
    }
    weights = np.array(
        [(class_count * effective_prior[entry.name]) ** tau for entry in legend],
        dtype=np.float64,
    )
    names_by_code = {entry.code: entry.name for entry in legend}
    class_tiles = sorted(
        path
        for path in run_dir.glob("TERRA_MODIS_*_class_*.tif")
        if not path.stem.endswith("_clipped") and "mosaic" not in path.name
    )

    for class_path in class_tiles:
        probability_path = _probability_path(class_path)
        if probability_path is None:
            continue

        with rasterio.open(class_path) as class_source:
            classes = class_source.read(1)
            class_nodata = class_source.nodata
        with rasterio.open(probability_path) as probability_source:
            if (
                probability_source.height != classes.shape[0]
                or probability_source.width != classes.shape[1]
                or probability_source.count != class_count
            ):
                continue
            probabilities = probability_source.read().astype(np.float64, copy=False)
            probability_nodata = probability_source.nodata

        tile_stats: _PriorTileStats = {"pixels_changed": 0, "changes": {}}
        stats["per_tile"][class_path.name] = tile_stats
        if tau == 0:
            continue

        invalid = ~np.isfinite(probabilities)
        if probability_nodata is not None:
            if np.isnan(probability_nodata):
                invalid |= np.isnan(probabilities)
            else:
                invalid |= probabilities == probability_nodata

        comparable = probabilities * weights[:, np.newaxis, np.newaxis]
        comparable[invalid] = -np.inf
        valid_pixels = np.any(~invalid, axis=0)
        if class_nodata is not None:
            valid_pixels &= classes != class_nodata
        winning_codes = np.argmax(comparable, axis=0) + 1
        changed = valid_pixels & (winning_codes != classes)
        changed_count = int(np.count_nonzero(changed))
        if changed_count == 0:
            continue

        old_codes = classes[changed].copy()
        new_codes = winning_codes[changed]
        classes[changed] = new_codes.astype(classes.dtype, copy=False)
        with rasterio.open(class_path, "r+") as destination:
            destination.write(classes, 1)

        pairs, pair_counts = np.unique(
            np.column_stack((old_codes, new_codes)),
            axis=0,
            return_counts=True,
        )
        for (old_code, new_code), count in zip(pairs, pair_counts, strict=True):
            old_name = names_by_code.get(int(old_code), str(int(old_code)))
            new_name = names_by_code.get(int(new_code), str(int(new_code)))
            change_name = f"{old_name}->{new_name}"
            tile_stats["changes"][change_name] = int(count)
            stats["changes"][change_name] = stats["changes"].get(change_name, 0) + int(count)
        tile_stats["pixels_changed"] = changed_count
        stats["pixels_changed"] += changed_count

    _write_stats(run_dir, stats, "prior_constraint.json")
    return stats


def constrain_urban(
    run_dir: Path,
    *,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    builtup_raster: str | Path | None = None,
    footprint_year: int | None = None,
) -> _FootprintStats:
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
    prior: dict[str, float] | None = None,
    tau: float = 0.0,
) -> _FootprintStats:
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
    code_prior = (
        None
        if prior is None
        else {code: prior.get(name, _PRIOR_FLOOR) for code, name in names_by_code.items()}
    )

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
                prior=code_prior,
                tau=tau,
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
    prior: dict[str, float] | None = None,
    tau: float = 0.0,
) -> dict[str, _FootprintStats]:
    """Constrain several predicted classes to their configured MapBiomas footprints."""
    if prior is None:
        prior_path = Path(run_dir) / "prior_constraint.json"
        if prior_path.exists():
            prior_stats = json.loads(prior_path.read_text(encoding="utf-8"))
            prior = prior_stats["prior"]
            tau = prior_stats["tau"]
        else:
            tau = 0.0

    resolved_overrides = overrides or {}
    results: dict[str, _FootprintStats] = {}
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
            prior=prior,
            tau=tau,
        )
    return results


def _reclassify_tile(
    class_path: Path,
    *,
    target_code: int,
    codes: Iterable[int],
    class_count: int,
    names_by_code: dict[int, str],
    radius_px: int,
    builtup_source,
    builtup_raster: str | Path | None,
    footprint_year: int | None,
    stack: ExitStack,
    prior: dict[int, float] | None = None,
    tau: float = 0.0,
) -> tuple[object | None, _FootprintTileStats]:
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

    tile_stats: _FootprintTileStats = {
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
        prior=prior,
        tau=tau,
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


def _empty_stats(max_distance_m: float) -> _FootprintStats:
    return {
        "urban_code": None,
        "max_distance_m": float(max_distance_m),
        "reclassified_pixels": 0,
        "kept_pixels": 0,
        "unresolved_pixels": 0,
        "per_target_class": {},
        "tiles": [],
    }


def _write_stats(run_dir: Path, stats: object, stats_name: str) -> None:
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
    codes: Iterable[int],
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
    prior: dict[int, float] | None = None,
    tau: float = 0.0,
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
    if prior is not None:
        included_codes = np.flatnonzero(included_indexes) + 1
        weights = np.array(
            [
                (class_count * max(prior.get(int(code), _PRIOR_FLOOR), _PRIOR_FLOOR)) ** tau
                for code in included_codes
            ],
            dtype=np.float64,
        )
        np.multiply(
            comparable,
            weights[:, np.newaxis],
            out=comparable,
            where=np.isfinite(comparable),
        )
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
