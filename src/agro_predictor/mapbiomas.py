"""Era-calibrated training samples from MapBiomas Collection 10.

The canned sitsdata samples carry 2006-2016 MODIS signatures; Terra's orbital
drift makes recent MODIS years look different, so a model for a recent crop
year must be trained on series from that same era. MapBiomas provides the
labels: Brazil-wide 30 m annual land-cover COGs on public cloud storage,
readable by windowed range-requests with no full download.

A point qualifies as a training sample when its class is identical in the two
most recent MapBiomas years (stability) and uniform across the ~250 m MODIS
footprint (homogeneity). The output CSV feeds sits_get_data, which extracts
each point's MODIS time series for the requested crop-year window.
"""

import hashlib
import json
import logging
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.roi import fetch_state_boundary

log = logging.getLogger(__name__)

# Keep Collection 10 pinned: rotating collections during the historical sweep would
# silently mix land-cover legends and methodology. Do not bump it without a
# coordinated re-check of every already-generated year.
MAPBIOMAS_URL = (
    "https://storage.googleapis.com/mapbiomas-public/"
    "initiatives/brasil/collection_10/lulc/coverage/brazil_coverage_{year}.tif"
)
STABILITY_YEARS = (2023, 2024)
LEGEND_VERSION = "mb-c10-v3"


def stability_years_for(
    crop_year_end: int,
    latest_available: int = 2024,
) -> tuple[int, int]:
    """Return the capped (year - 1, year) MapBiomas stability pair."""
    year = min(crop_year_end, latest_available)
    return (year - 1, year)


ExtraRegion = tuple[float, float, float, float, int]  # lon_min, lat_min, lon_max, lat_max, windows
PoolPoint = tuple[float, float, int]

# MapBiomas class id -> training label. Mosaic/ambiguous classes are omitted
# on purpose: a 250 m MODIS pixel of them has no single-class signature.
# Mangrove (5) and Floodable Forest (6) are MapBiomas Forest Formation subtypes.
# Grassland (12) is a distinct trainable class rather than a Pasture subtype.
# Cotton (62) is dropped: weak CONAB correlation, with second-crop cotton covered by Soybean (39).
CLASS_MAP = {
    3: "Forest",
    4: "Cerrado",
    5: "Forest",
    6: "Forest",
    9: "Planted_Forest",
    11: "Wetland",
    12: "Grassland",
    15: "Pasture",
    20: "Sugarcane",
    23: "Bare",
    24: "Urban",
    25: "Bare",
    29: "Bare",  # Code 30 (mining) is deliberately excluded from Bare.
    33: "Water",
    39: "Soybean",
    40: "Rice",
    46: "Coffee",
}

OPTIONAL_CLASS_CODES: dict[str, set[int]] = {"Other_Crop": {41}}

STATE_CLASS_MAP_OVERRIDES: dict[str, dict[int, str]] = {}


def class_map_for_state(uf: str, *, extra_classes: Iterable[str] = ()) -> dict[int, str]:
    class_map = CLASS_MAP | STATE_CLASS_MAP_OVERRIDES.get(uf.upper(), {})
    for class_name in sorted(set(extra_classes)):
        try:
            class_codes = OPTIONAL_CLASS_CODES[class_name]
        except KeyError as error:
            valid_names = ", ".join(OPTIONAL_CLASS_CODES)
            raise ValueError(
                f"Unknown optional class {class_name!r}. Valid optional classes: {valid_names}"
            ) from error
        for class_code in sorted(class_codes):
            class_map[class_code] = class_name
    return class_map


# A MODIS pixel (231.66 m) spans ~7.7 MapBiomas pixels (30 m); an 8x8 block
# must be single-class for the point to be usable at MODIS scale.
BLOCK = 8

# Classes need enough samples across multiple windows to teach the random
# forest a spatially representative signature.
MIN_CLASS_SAMPLES = 80
MIN_CLASS_WINDOWS = 3


@dataclass(frozen=True)
class PointPool:
    """Stable points and RNG state captured after the raster window loop."""

    primary: dict[str, list[PoolPoint]]
    overflow: dict[str, list[PoolPoint]]
    primary_windows: dict[str, list[int]]
    rng_state: Mapping[str, Any]
    windows_visited: int


def pool_cache_key(
    uf: str,
    *,
    stability_years: tuple[int, int],
    seed: int,
    per_class: int,
    max_windows: int,
    window_px: int,
    min_windows: int,
    extra_regions: tuple,
    extra_classes: Iterable[str] = (),
) -> str:
    """Return a stable digest of every input that determines a point pool."""
    requested_extra_classes = tuple(extra_classes)
    inputs: dict[str, object] = {
        "uf": uf,
        "stability_years": stability_years,
        "seed": seed,
        "per_class": per_class,
        "max_windows": max_windows,
        "window_px": window_px,
        "min_windows": min_windows,
        "extra_regions": extra_regions,
        "mapbiomas_url": MAPBIOMAS_URL,
        "class_map": sorted(class_map_for_state(uf, extra_classes=requested_extra_classes).items()),
        "block": BLOCK,
        "min_class_samples": MIN_CLASS_SAMPLES,
        "min_class_windows": MIN_CLASS_WINDOWS,
        "legend_version": LEGEND_VERSION,
    }
    if requested_extra_classes:
        inputs["extra_classes"] = sorted(set(requested_extra_classes))
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def collect_stable_points(
    uf: str,
    *,
    stability_years: tuple[int, int],
    seed: int,
    per_class: int,
    max_windows: int,
    window_px: int,
    min_windows: int,
    extra_regions: tuple[ExtraRegion, ...] = (),
    extra_classes: Iterable[str] = (),
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> PointPool:
    """Collect stable points from MapBiomas COG windows, with an optional disk cache."""
    requested_extra_classes = tuple(extra_classes)
    cache_path = None
    if use_cache:
        cache_root = cache_dir or config.LABELS_CACHE_DIR / "mapbiomas_points"
        key = pool_cache_key(
            uf,
            stability_years=stability_years,
            seed=seed,
            per_class=per_class,
            max_windows=max_windows,
            window_px=window_px,
            min_windows=min_windows,
            extra_regions=extra_regions,
            extra_classes=requested_extra_classes,
        )
        cache_path = cache_root / f"{uf}_{key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return PointPool(
                primary={
                    label: [tuple(point) for point in points]
                    for label, points in cached["primary"].items()
                },
                overflow={
                    label: [tuple(point) for point in points]
                    for label, points in cached["overflow"].items()
                },
                primary_windows=cached["primary_windows"],
                rng_state=cached["rng_state"],
                windows_visited=cached["windows_visited"],
            )

    class_map = class_map_for_state(uf, extra_classes=requested_extra_classes)
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    boundary = gpd.read_file(fetch_state_boundary(uf)).to_crs(epsg=4326)
    lon_min, lat_min, lon_max, lat_max = boundary.total_bounds

    rng = np.random.default_rng(seed)
    primary: dict[str, list[PoolPoint]] = {label: [] for label in class_map.values()}
    overflow: dict[str, list[PoolPoint]] = {label: [] for label in class_map.values()}
    primary_windows: dict[str, set[int]] = {label: set() for label in class_map.values()}
    per_window_cap = max(1, per_class // 5)

    old, new = (rasterio.open(MAPBIOMAS_URL.format(year=year)) for year in stability_years)
    try:

        def _run_window(lon: float, lat: float, window_index: int) -> None:
            window_points: dict[str, list[tuple[float, float]]] = {
                label: [] for label in class_map.values()
            }
            for label, point in _stable_blocks_in_window(new, old, lon, lat, window_px, class_map):
                window_points[label].append(point)
            for label, points in window_points.items():
                _accept_window_points(
                    primary,
                    overflow,
                    primary_windows,
                    label,
                    points,
                    window_index,
                    per_window_cap,
                )

        window_index = 0
        for i in range(max_windows):
            if _should_stop(primary, per_class, i, min_windows):
                break
            lon = rng.uniform(lon_min, lon_max)
            lat = rng.uniform(lat_min, lat_max)
            _run_window(lon, lat, window_index)
            window_index += 1
            if (i + 1) % 10 == 0:
                done = {label: len(points) for label, points in primary.items()}
                log.info(f"window {i + 1}/{max_windows}: {done}")

        for (
            region_lon_min,
            region_lat_min,
            region_lon_max,
            region_lat_max,
            windows,
        ) in extra_regions:
            log.info(
                f"extra region ({region_lon_min:.2f}, {region_lat_min:.2f}, "
                f"{region_lon_max:.2f}, {region_lat_max:.2f}): {windows} window(s)"
            )
            for _ in range(windows):
                lon = rng.uniform(region_lon_min, region_lon_max)
                lat = rng.uniform(region_lat_min, region_lat_max)
                _run_window(lon, lat, window_index)
                window_index += 1

        rng_state = rng.bit_generator.state
    finally:
        old.close()
        new.close()

    pool = PointPool(
        primary=primary,
        overflow=overflow,
        primary_windows={label: sorted(windows) for label, windows in primary_windows.items()},
        rng_state=rng_state,
        windows_visited=window_index,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "primary": pool.primary,
                    "overflow": pool.overflow,
                    "primary_windows": pool.primary_windows,
                    "rng_state": pool.rng_state,
                    "windows_visited": pool.windows_visited,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
    return pool


def _points_inside_state(points: list[PoolPoint], state_shape) -> list[PoolPoint]:
    """Return points strictly inside the state while preserving their order and types."""
    if not points:
        return []
    point_array = np.asarray(points, dtype=object)
    inside = shapely.contains_xy(
        state_shape,
        point_array[:, 0].astype(float, copy=False),
        point_array[:, 1].astype(float, copy=False),
    )
    return [cast(PoolPoint, tuple(point)) for point in point_array[inside].tolist()]


def select_samples(
    pool: PointPool,
    uf: str,
    start_date: str,
    end_date: str,
    per_class: int,
    *,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Select sits-ready samples from a collected stable-point pool."""
    if rng is None:
        rng = np.random.default_rng()

    boundary = gpd.read_file(fetch_state_boundary(uf)).to_crs(epsg=4326)
    state_shape = boundary.union_all()
    log.info(
        f"windows per class: "
        f"{ {label: len(windows) for label, windows in pool.primary_windows.items()} }"
    )

    rows = []
    for label, points in pool.primary.items():
        primary_inside = _points_inside_state(points, state_shape)
        overflow_inside = _points_inside_state(pool.overflow[label], state_shape)
        selection_pool, used_overflow = _selection_pool(primary_inside, overflow_inside, per_class)
        deduped_pool = _dedupe_points(selection_pool)
        duplicate_count = len(selection_pool) - len(deduped_pool)
        selection_pool = deduped_pool
        if duplicate_count:
            log.warning(
                f"{label}: dropped {duplicate_count} duplicate point(s) from overlapping windows"
            )
        if used_overflow:
            contributing_windows = {point[2] for point in selection_pool}
            log.warning(
                f"{label} is spatially concentrated: relaxed per-window cap "
                f"(points from {len(contributing_windows)} window(s))"
            )
        reason = _drop_reason(selection_pool)
        if reason:
            log.warning(f"Dropping {label}: {reason}")
            continue
        chosen = rng.choice(
            len(selection_pool),
            size=min(per_class, len(selection_pool)),
            replace=False,
        )
        rows += [
            {
                "longitude": round(selection_pool[j][0], 6),
                "latitude": round(selection_pool[j][1], 6),
                "start_date": start_date,
                "end_date": end_date,
                "label": label,
            }
            for j in chosen
        ]
    frame = pd.DataFrame(rows)
    frame.attrs["legend_version"] = LEGEND_VERSION
    if not frame.empty:
        log.info(f"Sampled per class: {frame['label'].value_counts().to_dict()}")
    return frame


def sample_state(
    uf: str,
    start_date: str,
    end_date: str,
    per_class: int = 200,
    max_windows: int = 200,
    window_px: int = 2048,
    seed: int = 42,
    min_windows: int = 40,
    extra_regions: tuple[ExtraRegion, ...] = (),
    *,
    extra_classes: Iterable[str] = (),
    stability_years: tuple[int, int] | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Sample stable, homogeneous MapBiomas points across a state.

    Returns a sits-ready frame: longitude, latitude, start_date, end_date, label.
    """
    years = stability_years if stability_years is not None else STABILITY_YEARS
    pool = collect_stable_points(
        uf,
        stability_years=years,
        seed=seed,
        per_class=per_class,
        max_windows=max_windows,
        window_px=window_px,
        min_windows=min_windows,
        extra_regions=extra_regions,
        extra_classes=extra_classes,
        use_cache=use_cache,
    )
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = pool.rng_state
    return select_samples(pool, uf, start_date, end_date, per_class, rng=rng)


def write_sample_sidecar(
    csv_path: Path,
    *,
    uf: str,
    stability_years: tuple[int, int],
    seed: int,
    per_class: int,
    legend_version: str,
    class_map: dict[int, str],
    pool_key: str,
    extra_classes: Iterable[str] = (),
) -> Path:
    """Write sample provenance beside a CSV and return the metadata path."""
    sidecar_path = Path(f"{csv_path}.meta.json")
    # JSON object keys are strings, so class IDs are stringified by json.dumps.
    metadata: dict[str, object] = {
        "uf": uf,
        "stability_years": stability_years,
        "seed": seed,
        "per_class": per_class,
        "legend_version": legend_version,
        "class_map": class_map,
        "pool_key": pool_key,
    }
    requested_extra_classes = tuple(extra_classes)
    if requested_extra_classes:
        metadata["extra_classes"] = requested_extra_classes
    sidecar_path.write_text(
        f"{json.dumps(metadata, indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )
    return sidecar_path


def _should_stop(
    primary: dict[str, list[PoolPoint]],
    per_class: int,
    windows_visited: int,
    min_windows: int,
) -> bool:
    """Return whether every pool is full after enough windows were visited."""
    return windows_visited >= min_windows and all(
        len(points) >= per_class for points in primary.values()
    )


def _accept_window_points(
    primary: dict[str, list[tuple[float, float, int]]],
    overflow: dict[str, list[tuple[float, float, int]]],
    primary_windows: dict[str, set[int]],
    label: str,
    points: list[tuple[float, float]],
    window_index: int,
    per_window_cap: int,
) -> None:
    """Retain capped primary and overflow points without overall pool limits."""
    primary_points = primary[label]
    overflow_points = overflow[label]
    primary_count = min(len(points), per_window_cap)
    overflow_count = min(len(points) - primary_count, per_window_cap)

    new_primary = [(*point, window_index) for point in points[:primary_count]]
    primary_points.extend(new_primary)
    if new_primary:
        primary_windows[label].add(window_index)

    overflow_points.extend(
        (*point, window_index) for point in points[primary_count : primary_count + overflow_count]
    )


def _selection_pool(
    primary: list[tuple[float, float, int]],
    overflow: list[tuple[float, float, int]],
    per_class: int,
) -> tuple[list[tuple[float, float, int]], list[tuple[float, float, int]]]:
    """Return primary points, topped up by overflow in deterministic window order."""
    if len(primary) >= per_class:
        return list(primary), []

    ordered_overflow = [
        point for _, point in sorted(enumerate(overflow), key=lambda item: (item[1][2], item[0]))
    ]
    used_overflow = ordered_overflow[: per_class - len(primary)]
    return [*primary, *used_overflow], used_overflow


def _dedupe_points(
    points: list[tuple[float, float, int]],
) -> list[tuple[float, float, int]]:
    """Remove duplicate coordinates while retaining their first provenance."""
    seen: set[tuple[float, float]] = set()
    deduped = []
    for point in points:
        coordinates = point[:2]
        if coordinates in seen:
            continue
        seen.add(coordinates)
        deduped.append(point)
    return deduped


def _drop_reason(
    selection_pool: list[tuple[float, float, int]],
    min_samples: int | None = None,
    min_windows: int | None = None,
) -> str | None:
    """Return why this class must be dropped, or None if it is viable."""
    if min_samples is None:
        min_samples = MIN_CLASS_SAMPLES
    if min_windows is None:
        min_windows = MIN_CLASS_WINDOWS

    sample_count = len(selection_pool)
    window_count = len({point[2] for point in selection_pool})
    if sample_count >= min_samples and window_count >= min_windows:
        return None
    return (
        f"only {sample_count} usable points across {window_count} window(s) "
        f"(need >={min_samples} across >={min_windows})"
    )


def _stable_blocks_in_window(
    new_src,
    old_src,
    lon: float,
    lat: float,
    window_px: int,
    class_map: dict[int, str],
):
    """Yield (label, (lon, lat)) for every stable single-class 8x8 block."""
    row, col = new_src.index(lon, lat)
    row = max(0, min(row, new_src.height - window_px))
    col = max(0, min(col, new_src.width - window_px))
    window = Window(col, row, window_px, window_px)
    a_new = new_src.read(1, window=window)
    a_old = old_src.read(1, window=window)

    side = (window_px // BLOCK) * BLOCK
    blocks_new = a_new[:side, :side].reshape(side // BLOCK, BLOCK, side // BLOCK, BLOCK)
    blocks_old = a_old[:side, :side].reshape(side // BLOCK, BLOCK, side // BLOCK, BLOCK)
    first = blocks_new[:, :1, :, :1]
    uniform = (blocks_new == first).all(axis=(1, 3)) & (blocks_old == first).all(axis=(1, 3))
    classes = blocks_new[:, 0, :, 0]

    block_rows, block_cols = np.nonzero(uniform)
    class_ids = classes[block_rows, block_cols]
    mapped_codes = np.fromiter(class_map, dtype=classes.dtype, count=len(class_map))
    mapped = np.isin(class_ids, mapped_codes)
    block_rows = block_rows[mapped]
    block_cols = block_cols[mapped]
    class_ids = class_ids[mapped]

    center_rows = row + block_rows * BLOCK + BLOCK // 2
    center_cols = col + block_cols * BLOCK + BLOCK // 2
    xs, ys = rasterio.transform.xy(new_src.transform, center_rows, center_cols)
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    for class_id, label in class_map.items():
        class_matches = class_ids == class_id
        for x, y in zip(xs[class_matches], ys[class_matches], strict=True):
            yield label, (x, y)
