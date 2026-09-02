"""Build bounded, ranked review queues from completed classification runs."""

from __future__ import annotations

import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import xy
from rasterio.warp import transform as warp_transform
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from agro_predictor import config, geo, runs
from agro_predictor.labeler import db
from agro_predictor.labeler.models import Candidate, Run

STRATEGIES = ("uncertainty", "stratified", "high_confidence", "mixed")
_OVERSAMPLE_FACTOR = 50
_WGS84 = CRS.from_epsg(4326)


@dataclass(frozen=True)
class CandidateSpec:
    """An in-memory review candidate ready for persistence."""

    source_tile: str
    row_idx: int
    col_idx: int
    longitude: float
    latitude: float
    footprint_geojson: str
    predicted_label: str
    probabilities: dict[str, float]
    confidence: float
    margin: float
    entropy: float
    strategy: str
    priority: float


@dataclass(frozen=True)
class BuildResult:
    run_name: str
    inserted: int
    skipped_existing: int
    per_class: dict[str, int]
    per_strategy: dict[str, int]


@dataclass(frozen=True)
class _RawCandidate:
    source_tile: str
    row_idx: int
    col_idx: int
    native_x: float
    native_y: float
    longitude: float | None
    latitude: float | None
    predicted_label: str
    probabilities: tuple[float, ...]
    confidence: float
    margin: float
    entropy: float


class _ArrayPool:
    """Keep the lowest-scored pixels using batched NumPy accumulation."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._scores: list[np.ndarray] = []
        self._tile_indices: list[np.ndarray] = []
        self._rows: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._window_ids: list[np.ndarray] = []
        self._positions: list[np.ndarray] = []
        self._factories: dict[int, _WindowCandidateFactory] = {}
        self._length = 0

    def add_factory(self, window_id: int, factory: _WindowCandidateFactory) -> None:
        self._factories[window_id] = factory

    def offer_batch(
        self,
        scores: np.ndarray,
        tile_index: int,
        rows: np.ndarray,
        cols: np.ndarray,
        window_id: int,
        positions: np.ndarray,
    ) -> None:
        scores = np.asarray(scores, dtype=np.float64).ravel()
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        positions = np.asarray(positions, dtype=np.int64).ravel()
        length = len(scores)
        if not (len(rows) == len(cols) == len(positions) == length):
            raise ValueError("scores, rows, cols, and positions must have the same length")
        if length == 0:
            return
        if window_id not in self._factories:
            raise ValueError(f"No candidate factory registered for window {window_id}")

        self._scores.append(scores.copy())
        self._tile_indices.append(np.full(length, tile_index, dtype=np.int64))
        self._rows.append(rows.copy())
        self._cols.append(cols.copy())
        self._window_ids.append(np.full(length, window_id, dtype=np.int64))
        self._positions.append(positions.copy())
        self._length += length
        if self._length > 2 * self.limit:
            self._compact()

    def _compact(self) -> None:
        if self._length == 0:
            return

        scores = np.concatenate(self._scores)
        tile_indices = np.concatenate(self._tile_indices)
        rows = np.concatenate(self._rows)
        cols = np.concatenate(self._cols)
        window_ids = np.concatenate(self._window_ids)
        positions = np.concatenate(self._positions)
        order = np.lexsort((cols, rows, tile_indices, scores))[: self.limit]

        self._scores = [scores[order]]
        self._tile_indices = [tile_indices[order]]
        self._rows = [rows[order]]
        self._cols = [cols[order]]
        self._window_ids = [window_ids[order]]
        self._positions = [positions[order]]
        self._length = len(order)
        retained_windows = set(self._window_ids[0].tolist())
        self._factories = {
            window_id: factory
            for window_id, factory in self._factories.items()
            if window_id in retained_windows
        }

    def sorted_items(self) -> list[tuple[float, _RawCandidate]]:
        self._compact()
        if self._length == 0:
            return []
        return [
            (float(score), self._factories[int(window_id)].get(int(position)))
            for score, window_id, position in zip(
                self._scores[0],
                self._window_ids[0],
                self._positions[0],
                strict=True,
            )
        ]


class _SpatialHash:
    def __init__(self, distance: float) -> None:
        self.distance = distance
        self._cells: dict[tuple[int, int], list[tuple[float, float]]] = {}

    def add(self, x_coord: float, y_coord: float) -> None:
        if self.distance <= 0:
            return
        self._cells.setdefault(self._cell(x_coord, y_coord), []).append((x_coord, y_coord))

    def has_nearby(self, x_coord: float, y_coord: float) -> bool:
        if self.distance <= 0:
            return False
        cell_x, cell_y = self._cell(x_coord, y_coord)
        distance_squared = self.distance * self.distance
        for neighbor_x in range(cell_x - 1, cell_x + 2):
            for neighbor_y in range(cell_y - 1, cell_y + 2):
                for other_x, other_y in self._cells.get((neighbor_x, neighbor_y), ()):
                    if (x_coord - other_x) ** 2 + (y_coord - other_y) ** 2 < distance_squared:
                        return True
        return False

    def _cell(self, x_coord: float, y_coord: float) -> tuple[int, int]:
        return math.floor(x_coord / self.distance), math.floor(y_coord / self.distance)


@dataclass(frozen=True)
class _TileContext:
    transform: Affine
    crs: CRS
    exclusions: _SpatialHash


@dataclass
class _WindowCandidateFactory:
    source_tile: str
    code_names: dict[int, str]
    class_codes: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    native_x: np.ndarray
    native_y: np.ndarray
    longitude_values: np.ndarray | None
    latitude_values: np.ndarray | None
    normalized: np.ndarray
    confidence: np.ndarray
    margins: np.ndarray
    entropy: np.ndarray
    cache: dict[int, _RawCandidate]

    def get(self, position: int) -> _RawCandidate:
        cached = self.cache.get(position)
        if cached is not None:
            return cached
        code = int(self.class_codes[position])
        candidate = _RawCandidate(
            source_tile=self.source_tile,
            row_idx=int(self.rows[position]),
            col_idx=int(self.cols[position]),
            native_x=float(self.native_x[position]),
            native_y=float(self.native_y[position]),
            longitude=(
                None if self.longitude_values is None else float(self.longitude_values[position])
            ),
            latitude=(
                None if self.latitude_values is None else float(self.latitude_values[position])
            ),
            predicted_label=self.code_names[code],
            probabilities=tuple(float(value) for value in self.normalized[:, position]),
            confidence=float(self.confidence[position]),
            margin=float(self.margins[position]),
            entropy=float(self.entropy[position]),
        )
        self.cache[position] = candidate
        return candidate


@dataclass(frozen=True)
class _WindowMetrics:
    class_codes: np.ndarray
    rows: np.ndarray
    cols: np.ndarray
    native_x: np.ndarray
    native_y: np.ndarray
    longitude_values: np.ndarray | None
    latitude_values: np.ndarray | None
    normalized: np.ndarray
    confidence: np.ndarray
    margins: np.ndarray
    entropy: np.ndarray
    stratified_scores: np.ndarray | None
    longitude_cells: np.ndarray | None
    latitude_cells: np.ndarray | None
    high_confidence_scores: np.ndarray | None


def _strategy_allocations(strategy: str, count: int) -> dict[str, int]:
    if strategy != "mixed":
        return {strategy: count}
    stratified = int(count * 0.2)
    high_confidence = int(count * 0.1)
    return {
        "uncertainty": count - stratified - high_confidence,
        "stratified": stratified,
        "high_confidence": high_confidence,
    }


def _validate_options(
    manifest: runs.RunManifest,
    strategy: str,
    count: int,
    min_distance_m: float,
    classes: tuple[str, ...] | None,
    high_confidence_threshold: float,
) -> dict[int, str]:
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Valid strategies: {', '.join(STRATEGIES)}"
        )
    if count < 0:
        raise ValueError("count must be non-negative")
    if min_distance_m < 0:
        raise ValueError("min_distance_m must be non-negative")
    if not 0 <= high_confidence_threshold <= 1:
        raise ValueError("high_confidence_threshold must be between 0 and 1")

    legend_names = tuple(entry.name for entry in manifest.legend)
    if classes is not None:
        unknown = sorted(set(classes) - set(legend_names))
        if unknown:
            raise ValueError(
                f"Unknown class(es): {', '.join(unknown)}. "
                f"Valid legend names: {', '.join(legend_names)}"
            )
        selected_names = set(classes)
    else:
        selected_names = set(legend_names)
    return {entry.code: entry.name for entry in manifest.legend if entry.name in selected_names}


def _load_exclusion_coordinates(exclude_points) -> tuple[np.ndarray, np.ndarray]:
    if exclude_points is None and config.LABELS_CSV_PATH.exists():
        from agro_predictor.labels import load_labels

        exclude_points = load_labels()
    if exclude_points is None:
        return np.array([], dtype=float), np.array([], dtype=float)

    missing = {"longitude", "latitude"} - set(exclude_points.columns)
    if missing:
        raise ValueError(
            "exclude_points is missing required column(s): " + ", ".join(sorted(missing))
        )
    longitudes = exclude_points["longitude"].to_numpy(dtype=float)
    latitudes = exclude_points["latitude"].to_numpy(dtype=float)
    if not (np.isfinite(longitudes).all() and np.isfinite(latitudes).all()):
        raise ValueError("exclude_points longitude/latitude values must be finite")
    return longitudes, latitudes


def _raster_by_tile(results: tuple[runs.ResultTif, ...]) -> dict[str, runs.ResultTif]:
    by_tile: dict[str, runs.ResultTif] = {}
    for result in results:
        by_tile.setdefault(result.tile, result)
    return by_tile


def _validate_raster_pair(probability_source, class_source, class_count: int, tile: str) -> None:
    if probability_source.count != class_count:
        raise RuntimeError(
            f"Probability raster for tile {tile} has {probability_source.count} bands; "
            f"expected {class_count}"
        )
    if class_source.count != 1:
        raise RuntimeError(f"Class raster for tile {tile} must have exactly one band")
    if probability_source.shape != class_source.shape:
        raise RuntimeError(f"Probability and class rasters for tile {tile} have different shapes")
    if not probability_source.transform.almost_equals(class_source.transform, precision=1e-7):
        raise RuntimeError(
            f"Probability and class rasters for tile {tile} have different transforms"
        )
    if probability_source.crs is None or class_source.crs is None:
        raise RuntimeError(f"Probability and class rasters for tile {tile} must declare a CRS")
    if probability_source.crs != class_source.crs:
        raise RuntimeError(f"Probability and class rasters for tile {tile} have different CRSs")


def _valid_probability_mask(values: np.ndarray, nodata_values: tuple) -> np.ndarray:
    valid = np.all(values >= 0, axis=0)
    for band, nodata_value in zip(values, nodata_values, strict=True):
        if nodata_value is None:
            continue
        if np.isnan(nodata_value):
            valid &= ~np.isnan(band)
        else:
            valid &= band != nodata_value
    return valid


def _lowest_indices(
    indices: np.ndarray,
    scores: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    limit: int,
) -> np.ndarray:
    if len(indices) > limit:
        local = np.argpartition(scores[indices], limit - 1)[:limit]
        indices = indices[local]
    order = np.lexsort((cols[indices], rows[indices], scores[indices]))
    return indices[order]


def _make_exclusion_hash(
    crs: CRS,
    longitudes: np.ndarray,
    latitudes: np.ndarray,
    min_distance_m: float,
) -> _SpatialHash:
    spatial_hash = _SpatialHash(min_distance_m)
    if len(longitudes) == 0 or min_distance_m <= 0:
        return spatial_hash
    if crs == _WGS84:
        x_coords, y_coords = longitudes, latitudes
    else:
        transformed = warp_transform(
            _WGS84,
            crs,
            longitudes.tolist(),
            latitudes.tolist(),
        )
        x_coords, y_coords = transformed
    for x_coord, y_coord in zip(x_coords, y_coords, strict=True):
        spatial_hash.add(float(x_coord), float(y_coord))
    return spatial_hash


def _window_metrics(
    probability_source,
    class_source,
    window,
    legend_size: int,
    code_names: dict[int, str],
    allocations: dict[str, int],
    rng: np.random.Generator,
) -> _WindowMetrics | None:
    probability_values = probability_source.read(window=window).astype(np.float64)
    class_values = class_source.read(1, window=window)
    valid = _valid_probability_mask(probability_values, probability_source.nodatavals)
    probability_sums = probability_values.sum(axis=0)
    valid &= probability_sums > 0
    valid &= class_values != 0
    valid &= class_values != 255
    if class_source.nodata is not None:
        valid &= class_values != class_source.nodata
    valid &= np.isin(class_values, tuple(code_names))

    flat_positions = np.flatnonzero(valid.ravel())
    if len(flat_positions) == 0:
        return None

    window_width = int(window.width)
    rows = int(window.row_off) + flat_positions // window_width
    cols = int(window.col_off) + flat_positions % window_width
    native_x, native_y = xy(
        probability_source.transform,
        rows,
        cols,
        offset="center",
    )
    native_x = np.asarray(native_x, dtype=float)
    native_y = np.asarray(native_y, dtype=float)

    flat_probabilities = probability_values.reshape(legend_size, -1)[:, flat_positions]
    sums = probability_sums.ravel()[flat_positions]
    normalized = flat_probabilities / sums
    if legend_size == 1:
        confidence = normalized[0]
        margins = confidence.copy()
        entropy = np.zeros_like(confidence)
    else:
        partitioned = np.partition(normalized, legend_size - 2, axis=0)
        confidence = partitioned[-1]
        margins = partitioned[-1] - partitioned[-2]
        log_values = np.zeros_like(normalized)
        np.log(normalized, out=log_values, where=normalized > 0)
        entropy = -(normalized * log_values).sum(axis=0) / math.log(legend_size)

    longitude_values: np.ndarray | None = None
    latitude_values: np.ndarray | None = None
    stratified_scores: np.ndarray | None = None
    longitude_cells: np.ndarray | None = None
    latitude_cells: np.ndarray | None = None
    if allocations.get("stratified", 0):
        if probability_source.crs == _WGS84:
            longitude_values = native_x.copy()
            latitude_values = native_y.copy()
        else:
            longitude_list, latitude_list = warp_transform(
                probability_source.crs,
                _WGS84,
                native_x.tolist(),
                native_y.tolist(),
            )
            longitude_values = np.asarray(longitude_list)
            latitude_values = np.asarray(latitude_list)
        longitude_cells, latitude_cells = geo.grid_cells(
            longitude_values,
            latitude_values,
            0.25,
        )
        stratified_scores = rng.random(len(flat_positions))

    high_confidence_scores = None
    if allocations.get("high_confidence", 0):
        high_confidence_scores = rng.random(len(flat_positions))

    return _WindowMetrics(
        class_codes=class_values.ravel()[flat_positions],
        rows=rows,
        cols=cols,
        native_x=native_x,
        native_y=native_y,
        longitude_values=longitude_values,
        latitude_values=latitude_values,
        normalized=normalized,
        confidence=confidence,
        margins=margins,
        entropy=entropy,
        stratified_scores=stratified_scores,
        longitude_cells=longitude_cells,
        latitude_cells=latitude_cells,
        high_confidence_scores=high_confidence_scores,
    )


def _offer_window(
    metrics: _WindowMetrics,
    tile_index: int,
    window_id: int,
    source_tile: str,
    code_names: dict[int, str],
    allocations: dict[str, int],
    pools: dict[str, dict[object, _ArrayPool]],
    class_pool_limit: int,
    stratified_pool_limit: int,
    high_confidence_threshold: float,
) -> None:
    offers: list[tuple[_ArrayPool, np.ndarray, np.ndarray]] = []
    for code, class_name in sorted(code_names.items()):
        class_indices = np.flatnonzero(metrics.class_codes == code)
        if len(class_indices) == 0:
            continue

        if allocations.get("uncertainty", 0):
            pool = pools["uncertainty"].setdefault(class_name, _ArrayPool(class_pool_limit))
            selected = _lowest_indices(
                class_indices,
                metrics.margins,
                metrics.rows,
                metrics.cols,
                pool.limit,
            )
            offers.append((pool, metrics.margins[selected], selected))

        if allocations.get("high_confidence", 0):
            high_confidence_scores = metrics.high_confidence_scores
            assert high_confidence_scores is not None
            eligible = class_indices[metrics.confidence[class_indices] >= high_confidence_threshold]
            if len(eligible):
                pool = pools["high_confidence"].setdefault(class_name, _ArrayPool(class_pool_limit))
                selected = _lowest_indices(
                    eligible,
                    high_confidence_scores,
                    metrics.rows,
                    metrics.cols,
                    pool.limit,
                )
                offers.append((pool, high_confidence_scores[selected], selected))

        if allocations.get("stratified", 0):
            longitude_cells = metrics.longitude_cells
            latitude_cells = metrics.latitude_cells
            stratified_scores = metrics.stratified_scores
            assert longitude_cells is not None
            assert latitude_cells is not None
            assert stratified_scores is not None
            class_cells = np.column_stack(
                (longitude_cells[class_indices], latitude_cells[class_indices])
            )
            for longitude_cell, latitude_cell in np.unique(class_cells, axis=0):
                in_cell = class_indices[
                    (longitude_cells[class_indices] == longitude_cell)
                    & (latitude_cells[class_indices] == latitude_cell)
                ]
                key = (class_name, int(longitude_cell), int(latitude_cell))
                pool = pools["stratified"].setdefault(key, _ArrayPool(stratified_pool_limit))
                selected = _lowest_indices(
                    in_cell,
                    stratified_scores,
                    metrics.rows,
                    metrics.cols,
                    pool.limit,
                )
                offers.append((pool, stratified_scores[selected], selected))

    if not offers:
        return

    offered_positions = np.unique(np.concatenate([positions for _, _, positions in offers]))
    factory = _WindowCandidateFactory(
        source_tile=source_tile,
        code_names=code_names,
        class_codes=metrics.class_codes[offered_positions].copy(),
        rows=metrics.rows[offered_positions].copy(),
        cols=metrics.cols[offered_positions].copy(),
        native_x=metrics.native_x[offered_positions].copy(),
        native_y=metrics.native_y[offered_positions].copy(),
        longitude_values=(
            None
            if metrics.longitude_values is None
            else metrics.longitude_values[offered_positions].copy()
        ),
        latitude_values=(
            None
            if metrics.latitude_values is None
            else metrics.latitude_values[offered_positions].copy()
        ),
        normalized=metrics.normalized[:, offered_positions].copy(),
        confidence=metrics.confidence[offered_positions].copy(),
        margins=metrics.margins[offered_positions].copy(),
        entropy=metrics.entropy[offered_positions].copy(),
        cache={},
    )
    for pool, scores, positions in offers:
        compact_positions = np.searchsorted(offered_positions, positions)
        pool.add_factory(window_id, factory)
        pool.offer_batch(
            scores,
            tile_index,
            metrics.rows[positions],
            metrics.cols[positions],
            window_id,
            compact_positions,
        )


def _scan_tile(
    tile_index: int,
    class_result: runs.ResultTif,
    probability_result: runs.ResultTif,
    code_names: dict[int, str],
    legend_size: int,
    allocations: dict[str, int],
    pools: dict[str, dict[object, _ArrayPool]],
    rng: np.random.Generator,
    high_confidence_threshold: float,
    exclusions: _SpatialHash,
) -> _TileContext:
    with (
        rasterio.open(probability_result.path) as probability_source,
        rasterio.open(class_result.path) as class_source,
    ):
        _validate_raster_pair(probability_source, class_source, legend_size, class_result.tile)
        context = _TileContext(probability_source.transform, probability_source.crs, exclusions)
        class_pool_limit = max(
            1,
            math.ceil(max(allocations.values(), default=0) / max(len(code_names), 1))
            * _OVERSAMPLE_FACTOR,
        )
        stratified_pool_limit = max(_OVERSAMPLE_FACTOR, allocations.get("stratified", 0))

        for block_index, (_, window) in enumerate(probability_source.block_windows()):
            metrics = _window_metrics(
                probability_source,
                class_source,
                window,
                legend_size,
                code_names,
                allocations,
                rng,
            )
            if metrics is None:
                continue
            window_id = (tile_index << 32) | block_index
            _offer_window(
                metrics,
                tile_index,
                window_id,
                class_result.tile,
                code_names,
                allocations,
                pools,
                class_pool_limit,
                stratified_pool_limit,
                high_confidence_threshold,
            )

        return context


def _round_robin_strata(
    pools: dict[tuple[str, int, int], _ArrayPool], limit: int
) -> list[tuple[float, _RawCandidate]]:
    by_class: dict[str, deque] = {}
    for key in sorted(pools):
        class_name = key[0]
        by_class.setdefault(class_name, deque()).append(deque(pools[key].sorted_items()))

    class_queue = deque(sorted(by_class))
    selected: list[tuple[float, _RawCandidate]] = []
    while class_queue and len(selected) < limit:
        class_name = class_queue.popleft()
        cell_queue = by_class[class_name]
        candidates = cell_queue.popleft()
        selected.append(candidates.popleft())
        if candidates:
            cell_queue.append(candidates)
        if cell_queue:
            class_queue.append(class_name)
    return selected


def _strategy_candidates(
    strategy: str,
    pools: dict[object, _ArrayPool],
    quota: int,
) -> list[tuple[float, _RawCandidate]]:
    if strategy == "stratified":
        stratified_pools = cast(dict[tuple[str, int, int], _ArrayPool], pools)
        candidates = _round_robin_strata(stratified_pools, quota * _OVERSAMPLE_FACTOR)
    else:
        candidates = [item for pool in pools.values() for item in pool.sorted_items()]
    return sorted(
        candidates,
        key=lambda item: (
            item[0],
            item[1].source_tile,
            item[1].row_idx,
            item[1].col_idx,
        ),
    )


def _rounded_probabilities(
    class_names: tuple[str, ...], probabilities: tuple[float, ...]
) -> dict[str, float]:
    rounded = [round(value, 4) for value in probabilities]
    correction = round(1.0 - sum(rounded), 4)
    if correction:
        largest = int(np.argmax(probabilities))
        rounded[largest] = round(rounded[largest] + correction, 4)
    return dict(zip(class_names, rounded, strict=True))


def _to_wgs84(crs: CRS, x_coords: list[float], y_coords: list[float]):
    if crs == _WGS84:
        return x_coords, y_coords
    return warp_transform(crs, _WGS84, x_coords, y_coords)


def _candidate_spec(
    raw: _RawCandidate,
    strategy: str,
    priority: float,
    context: _TileContext,
    class_names: tuple[str, ...],
) -> CandidateSpec:
    if raw.longitude is None or raw.latitude is None:
        longitude, latitude = _to_wgs84(context.crs, [raw.native_x], [raw.native_y])
        center_longitude = float(longitude[0])
        center_latitude = float(latitude[0])
    else:
        center_longitude = raw.longitude
        center_latitude = raw.latitude

    corner_offsets = ("ul", "ur", "lr", "ll")
    native_corners = [
        xy(context.transform, raw.row_idx, raw.col_idx, offset=offset) for offset in corner_offsets
    ]
    corner_longitudes, corner_latitudes = _to_wgs84(
        context.crs,
        [float(point[0]) for point in native_corners],
        [float(point[1]) for point in native_corners],
    )
    ring = [
        [float(longitude), float(latitude)]
        for longitude, latitude in zip(corner_longitudes, corner_latitudes, strict=True)
    ]
    ring.append(ring[0].copy())
    footprint = json.dumps({"type": "Polygon", "coordinates": [ring]}, separators=(",", ":"))

    return CandidateSpec(
        source_tile=raw.source_tile,
        row_idx=raw.row_idx,
        col_idx=raw.col_idx,
        longitude=center_longitude,
        latitude=center_latitude,
        footprint_geojson=footprint,
        predicted_label=raw.predicted_label,
        probabilities=_rounded_probabilities(class_names, raw.probabilities),
        confidence=raw.confidence,
        margin=raw.margin,
        entropy=raw.entropy,
        strategy=strategy,
        priority=float(priority),
    )


def _select_candidates(
    allocations: dict[str, int],
    pools: dict[str, dict[object, _ArrayPool]],
    contexts: dict[str, _TileContext],
    min_distance_m: float,
    class_names: tuple[str, ...],
) -> list[CandidateSpec]:
    selected: list[CandidateSpec] = []
    accepted_by_crs: dict[str, _SpatialHash] = {}
    seen_pixels: set[tuple[str, int, int]] = set()
    accepted_counts: Counter[str] = Counter()
    strategy_order = {name: index for index, name in enumerate(allocations)}
    ranked = [
        (priority, strategy_order[strategy], strategy, raw)
        for strategy, quota in allocations.items()
        for priority, raw in _strategy_candidates(strategy, pools[strategy], quota)
    ]
    ranked.sort(
        key=lambda item: (
            item[0],
            item[1],
            item[3].source_tile,
            item[3].row_idx,
            item[3].col_idx,
        )
    )

    for priority, _, strategy, raw in ranked:
        if accepted_counts[strategy] >= allocations[strategy]:
            continue
        pixel = (raw.source_tile, raw.row_idx, raw.col_idx)
        if pixel in seen_pixels:
            continue
        context = contexts[raw.source_tile]
        if context.exclusions.has_nearby(raw.native_x, raw.native_y):
            continue
        crs_key = context.crs.to_wkt()
        accepted = accepted_by_crs.setdefault(crs_key, _SpatialHash(min_distance_m))
        if accepted.has_nearby(raw.native_x, raw.native_y):
            continue

        accepted.add(raw.native_x, raw.native_y)
        seen_pixels.add(pixel)
        selected.append(_candidate_spec(raw, strategy, priority, context, class_names))
        accepted_counts[strategy] += 1
    return selected


def _persist_candidates(
    manifest: runs.RunManifest,
    candidates: list[CandidateSpec],
    db_path: Path,
) -> tuple[int, int]:
    engine = db.get_engine(db_path)
    db.init_db(engine)
    sessions = db.session_factory(engine)
    try:
        with sessions.begin() as session:
            run_row = session.scalar(select(Run).where(Run.name == manifest.name))
            if run_row is None:
                run_row = Run(
                    name=manifest.name,
                    path=str(manifest.path),
                    start_date=manifest.start_date,
                    end_date=manifest.end_date,
                    version=manifest.version,
                    manifest_hash=manifest.manifest_hash,
                )
                session.add(run_row)
                session.flush()
            else:
                run_row.path = str(manifest.path)
                run_row.start_date = manifest.start_date
                run_row.end_date = manifest.end_date
                run_row.version = manifest.version
                run_row.manifest_hash = manifest.manifest_hash

            rows = [
                {
                    "run_id": run_row.id,
                    "source_tile": candidate.source_tile,
                    "row_idx": candidate.row_idx,
                    "col_idx": candidate.col_idx,
                    "longitude": candidate.longitude,
                    "latitude": candidate.latitude,
                    "footprint_geojson": candidate.footprint_geojson,
                    "predicted_label": candidate.predicted_label,
                    "probabilities_json": json.dumps(
                        candidate.probabilities, separators=(",", ":")
                    ),
                    "confidence": candidate.confidence,
                    "margin": candidate.margin,
                    "entropy": candidate.entropy,
                    "strategy": candidate.strategy,
                    "priority": candidate.priority,
                    "status": "available",
                }
                for candidate in candidates
            ]
            if not rows:
                return 0, 0
            statement = (
                sqlite_insert(Candidate)
                .values(rows)
                .on_conflict_do_nothing(
                    index_elements=["run_id", "source_tile", "row_idx", "col_idx"]
                )
            )
            result = session.execute(statement)
            inserted = (
                result.rowcount  # type: ignore[attr-defined]  # SQLAlchemy Result stub omits rowcount
            )
            return inserted, len(rows) - inserted
    finally:
        engine.dispose()


def build_candidates(
    run_dir: Path,
    *,
    strategy: str = "mixed",
    count: int = 2000,
    min_distance_m: float = 3000.0,
    classes: tuple[str, ...] | None = None,
    exclude_points=None,
    high_confidence_threshold: float = 0.9,
    seed: int = 42,
    db_path: Path = db.DEFAULT_DB_PATH,
) -> BuildResult:
    """Scan one completed run and persist a ranked, spatially spaced review queue."""
    manifest = runs.load_manifest(run_dir)
    class_results = tuple(sorted(manifest.rasters.get("class", ()), key=lambda item: item.tile))
    if not class_results:
        raise RuntimeError(f"Run {manifest.name!r} has no class rasters")

    code_names = _validate_options(
        manifest,
        strategy,
        count,
        min_distance_m,
        classes,
        high_confidence_threshold,
    )
    allocations = _strategy_allocations(strategy, count)
    probability_by_tile = _raster_by_tile(manifest.rasters.get("probs", ()))
    probability_by_tile.update(_raster_by_tile(manifest.rasters.get("bayes", ())))
    missing_probability_tiles = [
        result.tile for result in class_results if result.tile not in probability_by_tile
    ]
    if missing_probability_tiles:
        raise RuntimeError(
            "No bayes or probs raster found for class tile(s): "
            + ", ".join(missing_probability_tiles)
        )

    exclusion_longitudes, exclusion_latitudes = _load_exclusion_coordinates(exclude_points)
    pools: dict[str, dict[object, _ArrayPool]] = {component: {} for component in allocations}
    contexts: dict[str, _TileContext] = {}
    exclusions_by_crs: dict[str, _SpatialHash] = {}
    rng = np.random.default_rng(seed)
    for tile_index, class_result in enumerate(class_results):
        probability_result = probability_by_tile[class_result.tile]
        with rasterio.open(probability_result.path) as probability_source:
            probability_crs = probability_source.crs
        if probability_crs is None:
            raise RuntimeError(
                f"Probability and class rasters for tile {class_result.tile} must declare a CRS"
            )
        crs_key = probability_crs.to_wkt()
        if crs_key not in exclusions_by_crs:
            exclusions_by_crs[crs_key] = _make_exclusion_hash(
                probability_crs,
                exclusion_longitudes,
                exclusion_latitudes,
                min_distance_m,
            )
        contexts[class_result.tile] = _scan_tile(
            tile_index,
            class_result,
            probability_result,
            code_names,
            len(manifest.legend),
            allocations,
            pools,
            rng,
            high_confidence_threshold,
            exclusions_by_crs[crs_key],
        )

    class_names = tuple(entry.name for entry in manifest.legend)
    selected = _select_candidates(allocations, pools, contexts, min_distance_m, class_names)
    inserted, skipped_existing = _persist_candidates(manifest, selected, Path(db_path))
    per_class = Counter(candidate.predicted_label for candidate in selected)
    per_strategy = Counter(candidate.strategy for candidate in selected)
    return BuildResult(
        run_name=manifest.name,
        inserted=inserted,
        skipped_existing=skipped_existing,
        per_class=dict(sorted(per_class.items())),
        per_strategy=dict(sorted(per_strategy.items())),
    )
