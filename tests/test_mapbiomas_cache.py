import json
from unittest.mock import Mock

import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from agro_predictor import mapbiomas


class FakeRaster:
    def __init__(self, values, read_calls):
        self.values = values
        self.read_calls = read_calls
        self.height, self.width = values.shape
        self.transform = Affine.translation(10.0, -4.0) * Affine.scale(0.01, -0.01)

    def index(self, lon, lat):
        row = 0 if lat > -4.16 else 16
        col = 0 if lon < 10.16 else 16
        return row, col

    def read(self, band, *, window):
        assert band == 1
        self.read_calls.append((int(window.row_off), int(window.col_off)))
        row = int(window.row_off)
        col = int(window.col_off)
        return self.values[
            row : row + int(window.height),
            col : col + int(window.width),
        ]

    def close(self):
        pass


@pytest.fixture
def synthetic_raster_harness(monkeypatch):
    boundary = Mock()
    boundary.to_crs.return_value = boundary
    boundary.union_all.return_value = box(10.0, -4.32, 10.32, -4.0)
    boundary.total_bounds = (10.0, -4.32, 10.32, -4.0)
    monkeypatch.setattr(mapbiomas, "fetch_state_boundary", lambda uf: "boundary.json")
    monkeypatch.setattr(mapbiomas.gpd, "read_file", lambda path: boundary)
    monkeypatch.setattr(
        mapbiomas,
        "class_map_for_state",
        lambda uf, *, extra_classes=(): {3: "Forest", 15: "Pasture"},
    )
    monkeypatch.setattr(mapbiomas, "MIN_CLASS_SAMPLES", 1)
    monkeypatch.setattr(mapbiomas, "MIN_CLASS_WINDOWS", 1)

    block_rows, block_cols = np.indices((4, 4))
    block_codes = np.where((block_rows + block_cols) % 2 == 0, 3, 15).astype(np.uint8)
    values = np.repeat(
        np.repeat(block_codes, mapbiomas.BLOCK, axis=0),
        mapbiomas.BLOCK,
        axis=1,
    )
    opened_urls = []
    read_calls = []

    def fake_open(url):
        opened_urls.append(url)
        return FakeRaster(values.copy(), read_calls)

    monkeypatch.setattr(mapbiomas.rasterio, "open", fake_open)
    return {"opened_urls": opened_urls, "read_calls": read_calls}


def _collection_args():
    return {
        "stability_years": (2023, 2024),
        "seed": 7,
        "per_class": 2,
        "max_windows": 4,
        "window_px": 16,
        "min_windows": 4,
        "extra_regions": (),
    }


def _select_with_restored_rng(pool):
    rng = np.random.default_rng(7)
    rng.bit_generator.state = pool.rng_state
    return mapbiomas.select_samples(
        pool,
        "MS",
        "2023-09-14",
        "2024-08-31",
        2,
        rng=rng,
    )


def test_sample_state_without_cache_is_byte_deterministic(synthetic_raster_harness):
    arguments = _collection_args()

    first = mapbiomas.sample_state(
        "MS",
        "2023-09-14",
        "2024-08-31",
        use_cache=False,
        **arguments,
    )
    second = mapbiomas.sample_state(
        "MS",
        "2023-09-14",
        "2024-08-31",
        use_cache=False,
        **arguments,
    )

    assert not first.empty
    assert first.equals(second)
    assert first.to_csv(index=False) == second.to_csv(index=False)
    assert len(synthetic_raster_harness["opened_urls"]) == 4


def test_collect_stable_points_cache_hit_skips_raster_reads(
    monkeypatch,
    tmp_path,
    synthetic_raster_harness,
):
    arguments = _collection_args()
    cold_pool = mapbiomas.collect_stable_points(
        "MS",
        cache_dir=tmp_path,
        use_cache=True,
        **arguments,
    )
    key = mapbiomas.pool_cache_key("MS", **arguments)
    cache_path = tmp_path / f"MS_{key}.json"

    assert cache_path.is_file()
    assert synthetic_raster_harness["read_calls"]
    cold_frame = _select_with_restored_rng(cold_pool)

    def fail_open(url):
        raise AssertionError(f"unexpected raster open on warm cache hit: {url}")

    monkeypatch.setattr(mapbiomas.rasterio, "open", fail_open)
    warm_pool = mapbiomas.collect_stable_points(
        "MS",
        cache_dir=tmp_path,
        use_cache=True,
        **arguments,
    )
    warm_frame = _select_with_restored_rng(warm_pool)

    assert warm_pool == cold_pool
    assert warm_frame.equals(cold_frame)
    assert warm_frame.to_csv(index=False) == cold_frame.to_csv(index=False)


def test_collect_stable_points_without_cache_neither_reads_nor_writes_cache(
    tmp_path,
    synthetic_raster_harness,
):
    arguments = _collection_args()
    key = mapbiomas.pool_cache_key("MS", **arguments)
    cache_dir = tmp_path / "disabled"
    cache_dir.mkdir()
    cache_path = cache_dir / f"MS_{key}.json"
    cache_path.write_text("sentinel", encoding="utf-8")

    pool = mapbiomas.collect_stable_points(
        "MS",
        cache_dir=cache_dir,
        use_cache=False,
        **arguments,
    )

    assert pool.windows_visited == arguments["max_windows"]
    assert cache_path.read_text(encoding="utf-8") == "sentinel"
    assert list(cache_dir.iterdir()) == [cache_path]
    assert synthetic_raster_harness["read_calls"]


def test_pool_cache_key_changes_for_every_pool_input(monkeypatch):
    arguments = {
        "stability_years": (2023, 2024),
        "seed": 42,
        "per_class": 200,
        "max_windows": 200,
        "window_px": 2048,
        "min_windows": 40,
        "extra_regions": (),
    }
    base = mapbiomas.pool_cache_key("ZZ", **arguments)

    assert len(base) == 16
    assert mapbiomas.pool_cache_key("ZZ", **arguments, extra_classes=("Other_Crop",)) != base
    assert mapbiomas.pool_cache_key("ZZ", **(arguments | {"seed": 43})) != base
    assert mapbiomas.pool_cache_key("ZZ", **(arguments | {"per_class": 201})) != base
    assert (
        mapbiomas.pool_cache_key(
            "ZZ",
            **(arguments | {"extra_regions": ((-55.0, -24.0, -54.0, -23.0, 2),)}),
        )
        != base
    )

    monkeypatch.setitem(mapbiomas.STATE_CLASS_MAP_OVERRIDES, "ZZ", {99: "Test_Class"})
    assert mapbiomas.pool_cache_key("ZZ", **arguments) != base


def test_write_sample_sidecar_records_expected_provenance(tmp_path):
    csv_path = tmp_path / "samples.csv"
    class_map = {3: "Forest", 15: "Pasture"}

    sidecar_path = mapbiomas.write_sample_sidecar(
        csv_path,
        uf="MS",
        stability_years=(2023, 2024),
        seed=42,
        per_class=200,
        legend_version="mb-c10-test",
        class_map=class_map,
        pool_key="0123456789abcdef",
    )

    assert sidecar_path == tmp_path / "samples.csv.meta.json"
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == {
        "uf": "MS",
        "stability_years": [2023, 2024],
        "seed": 42,
        "per_class": 200,
        "legend_version": "mb-c10-test",
        "class_map": {"3": "Forest", "15": "Pasture"},
        "pool_key": "0123456789abcdef",
    }


def test_write_sample_sidecar_records_requested_extra_classes(tmp_path):
    sidecar_path = mapbiomas.write_sample_sidecar(
        tmp_path / "samples.csv",
        uf="RS",
        stability_years=(2023, 2024),
        seed=42,
        per_class=200,
        legend_version="mb-c10-v3x",
        class_map=mapbiomas.class_map_for_state("RS", extra_classes=("Other_Crop",)),
        pool_key="fedcba9876543210",
        extra_classes=("Other_Crop",),
    )

    metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert metadata["extra_classes"] == ["Other_Crop"]
    assert metadata["class_map"]["41"] == "Other_Crop"
