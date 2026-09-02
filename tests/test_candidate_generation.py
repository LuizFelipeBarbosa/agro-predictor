import heapq
import json
import math
import sqlite3
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import xy
from rasterio.warp import transform as warp_transform

from agro_predictor.labeler.candidates import (
    _ArrayPool,
    _RawCandidate,
    _WindowCandidateFactory,
    build_candidates,
)
from conftest import RASTER_CRS, TRANSFORM


class _ReferenceBoundedPool:
    """Copy of the per-item heap implementation replaced by _ArrayPool."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._heap: list[tuple[float, int, int, int, _RawCandidate]] = []

    def offer(
        self,
        score: float,
        tie: tuple[int, int, int],
        candidate_factory: Callable[[], _RawCandidate],
    ) -> None:
        key = (-float(score), -tie[0], -tie[1], -tie[2])
        if len(self._heap) < self.limit:
            heapq.heappush(self._heap, (*key, candidate_factory()))
        elif key > self._heap[0][:4]:
            heapq.heapreplace(self._heap, (*key, candidate_factory()))

    def sorted_items(self) -> list[tuple[float, _RawCandidate]]:
        items = [(-entry[0], entry[4]) for entry in self._heap]
        return sorted(
            items,
            key=lambda item: (
                item[0],
                item[1].source_tile,
                item[1].row_idx,
                item[1].col_idx,
            ),
        )


def _empty_exclusions() -> pd.DataFrame:
    return pd.DataFrame(columns=["longitude", "latitude"])


def _constant_probabilities(shape, values=(6000, 3000, 1000)) -> np.ndarray:
    vector = np.asarray(values, dtype=np.uint16)[:, np.newaxis, np.newaxis]
    return np.broadcast_to(vector, (len(values), *shape)).copy()


def _candidate_rows(db_path: Path, columns: str = "*") -> list[tuple]:
    with sqlite3.connect(db_path) as connection:
        return connection.execute(
            f"SELECT {columns} FROM candidates ORDER BY source_tile, row_idx, col_idx"
        ).fetchall()


@pytest.mark.parametrize("limit", [1, 5, 50])
def test_array_pool_matches_reference_heap_for_tied_random_scores(limit):
    rng = np.random.default_rng(20260902)
    array_pool = _ArrayPool(limit)
    reference_pool = _ReferenceBoundedPool(limit)
    window_id = 0

    for tile_index in range(4):
        tile_scores = rng.integers(0, 8, size=173).astype(np.float64)
        start = 0
        while start < len(tile_scores):
            stop = min(start + int(rng.integers(1, 32)), len(tile_scores))
            scores = tile_scores[start:stop]
            pixel_indices = np.arange(start, stop)
            rows = pixel_indices // 19
            cols = pixel_indices % 19
            positions = np.arange(len(scores))
            factory = _WindowCandidateFactory(
                source_tile=f"tile-{tile_index:02d}",
                code_names={1: "class"},
                class_codes=np.ones(len(scores), dtype=np.uint8),
                rows=rows.copy(),
                cols=cols.copy(),
                native_x=cols.astype(float),
                native_y=rows.astype(float),
                longitude_values=None,
                latitude_values=None,
                normalized=np.ones((1, len(scores))),
                confidence=np.ones(len(scores)),
                margins=scores.copy(),
                entropy=np.zeros(len(scores)),
                cache={},
            )

            array_pool.add_factory(window_id, factory)
            array_pool.offer_batch(
                scores,
                tile_index,
                rows,
                cols,
                window_id,
                positions,
            )
            for position in positions:
                reference_pool.offer(
                    scores[position],
                    (tile_index, int(rows[position]), int(cols[position])),
                    lambda position=int(position), factory=factory: factory.get(position),
                )

            window_id += 1
            start = stop

    assert array_pool.sorted_items() == reference_pool.sorted_items()


def test_probability_margin_entropy_and_authoritative_class(make_run_dir, tmp_path):
    probabilities = np.array([[[2000]], [[3000]], [[5000]]], dtype=np.uint16)
    run_dir = make_run_dir(
        class_data=np.array([[2]], dtype=np.uint8),
        probability_data=probabilities,
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "math.sqlite"

    result = build_candidates(
        run_dir,
        strategy="uncertainty",
        count=1,
        min_distance_m=0,
        exclude_points=_empty_exclusions(),
        db_path=db_path,
    )

    assert result.inserted == 1
    row = _candidate_rows(
        db_path,
        "predicted_label, probabilities_json, confidence, margin, entropy",
    )[0]
    expected_entropy = -sum(value * math.log(value) for value in (0.2, 0.3, 0.5)) / math.log(3)
    assert row[0] == "Forest"
    assert json.loads(row[1]) == {"Cerrado": 0.2, "Forest": 0.3, "Pasture": 0.5}
    assert row[2] == pytest.approx(0.5)
    assert row[3] == pytest.approx(0.2)
    assert row[4] == pytest.approx(expected_entropy)


def test_footprint_uses_true_pixel_corners(make_run_dir, tmp_path):
    run_dir = make_run_dir(
        class_data=np.array([[1]], dtype=np.uint8),
        probability_data=_constant_probabilities((1, 1)),
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "geometry.sqlite"
    build_candidates(
        run_dir,
        strategy="uncertainty",
        count=1,
        min_distance_m=0,
        exclude_points=_empty_exclusions(),
        db_path=db_path,
    )

    footprint = json.loads(_candidate_rows(db_path, "footprint_geojson")[0][0])
    native_corners = [xy(TRANSFORM, 0, 0, offset=offset) for offset in ("ul", "ur", "lr", "ll")]
    longitudes, latitudes = warp_transform(
        RASTER_CRS,
        "EPSG:4326",
        [point[0] for point in native_corners],
        [point[1] for point in native_corners],
    )
    expected = [[lon, lat] for lon, lat in zip(longitudes, latitudes, strict=True)]
    expected.append(expected[0])

    assert footprint["type"] == "Polygon"
    assert len(footprint["coordinates"][0]) == 5
    assert np.asarray(footprint["coordinates"][0]) == pytest.approx(np.asarray(expected))


def test_nodata_and_zero_sum_pixels_are_excluded(make_run_dir, tmp_path):
    class_data = np.array([[1, 2], [3, 255]], dtype=np.uint8)
    probabilities = _constant_probabilities(class_data.shape)
    probabilities[0, 0, 1] = 65535
    probabilities[:, 1, 0] = 0
    run_dir = make_run_dir(
        class_data=class_data,
        probability_data=probabilities,
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "nodata.sqlite"

    result = build_candidates(
        run_dir,
        strategy="uncertainty",
        count=10,
        min_distance_m=0,
        exclude_points=_empty_exclusions(),
        db_path=db_path,
    )

    assert result.inserted == 1
    assert _candidate_rows(db_path, "row_idx, col_idx") == [(0, 0)]


def test_unknown_class_filter_lists_valid_legend_names(make_run_dir, tmp_path):
    run_dir = make_run_dir(with_mosaic=False)

    with pytest.raises(ValueError) as raised:
        build_candidates(
            run_dir,
            classes=("Unknown",),
            exclude_points=_empty_exclusions(),
            db_path=tmp_path / "unknown.sqlite",
        )

    message = str(raised.value)
    assert "Unknown" in message
    assert "Cerrado, Forest, Pasture" in message


def test_minimum_native_crs_distance_is_respected(make_run_dir, tmp_path):
    shape = (12, 12)
    class_data = (np.arange(np.prod(shape)).reshape(shape) % 3 + 1).astype(np.uint8)
    run_dir = make_run_dir(
        class_data=class_data,
        probability_data=_constant_probabilities(shape),
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "spacing.sqlite"
    minimum_distance = 500.0

    build_candidates(
        run_dir,
        strategy="uncertainty",
        count=100,
        min_distance_m=minimum_distance,
        exclude_points=_empty_exclusions(),
        db_path=db_path,
    )

    pixels = _candidate_rows(db_path, "row_idx, col_idx")
    assert len(pixels) > 1
    centers = [xy(TRANSFORM, row, col, offset="center") for row, col in pixels]
    for index, first in enumerate(centers):
        for second in centers[index + 1 :]:
            assert math.dist(first, second) >= minimum_distance


def test_same_seed_produces_identical_candidate_rows(make_run_dir, tmp_path):
    shape = (10, 10)
    class_data = (np.arange(np.prod(shape)).reshape(shape) % 3 + 1).astype(np.uint8)
    run_dir = make_run_dir(
        class_data=class_data,
        probability_data=_constant_probabilities(shape),
        probability_nodata=65535,
        with_mosaic=False,
    )
    first_db = tmp_path / "first.sqlite"
    second_db = tmp_path / "second.sqlite"

    for db_path in (first_db, second_db):
        build_candidates(
            run_dir,
            strategy="stratified",
            count=24,
            min_distance_m=0,
            exclude_points=_empty_exclusions(),
            seed=19,
            db_path=db_path,
        )

    assert _candidate_rows(first_db) == _candidate_rows(second_db)


def test_rebuild_skips_existing_pixels(make_run_dir, tmp_path):
    shape = (5, 5)
    run_dir = make_run_dir(
        class_data=np.ones(shape, dtype=np.uint8),
        probability_data=_constant_probabilities(shape),
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "rebuild.sqlite"
    kwargs = {
        "strategy": "uncertainty",
        "count": 8,
        "min_distance_m": 0,
        "exclude_points": _empty_exclusions(),
        "db_path": db_path,
    }

    first = build_candidates(run_dir, **kwargs)
    second = build_candidates(run_dir, **kwargs)

    assert (first.inserted, first.skipped_existing) == (8, 0)
    assert (second.inserted, second.skipped_existing) == (0, 8)
    assert len(_candidate_rows(db_path, "id")) == 8


def test_mixed_strategy_uses_component_allocations(make_run_dir, tmp_path):
    shape = (10, 10)
    class_data = (np.arange(np.prod(shape)).reshape(shape) % 3 + 1).astype(np.uint8)
    run_dir = make_run_dir(
        class_data=class_data,
        probability_data=_constant_probabilities(shape, (9400, 400, 200)),
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "mixed.sqlite"

    result = build_candidates(
        run_dir,
        strategy="mixed",
        count=30,
        min_distance_m=0,
        exclude_points=_empty_exclusions(),
        seed=7,
        db_path=db_path,
    )

    assert result.inserted == 30
    assert result.per_strategy == {
        "high_confidence": 3,
        "stratified": 6,
        "uncertainty": 21,
    }


def test_high_confidence_respects_threshold(make_run_dir, tmp_path):
    shape = (4, 4)
    probabilities = _constant_probabilities(shape, (9500, 300, 200))
    probabilities[:, 2:, :] = np.asarray([8000, 1000, 1000], dtype=np.uint16)[:, None, None]
    run_dir = make_run_dir(
        class_data=np.ones(shape, dtype=np.uint8),
        probability_data=probabilities,
        probability_nodata=65535,
        with_mosaic=False,
    )
    db_path = tmp_path / "high-confidence.sqlite"

    result = build_candidates(
        run_dir,
        strategy="high_confidence",
        count=20,
        min_distance_m=0,
        exclude_points=_empty_exclusions(),
        high_confidence_threshold=0.9,
        db_path=db_path,
    )

    confidences = [row[0] for row in _candidate_rows(db_path, "confidence")]
    assert result.inserted == 8
    assert confidences and all(confidence >= 0.9 for confidence in confidences)
