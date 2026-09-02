import logging
from unittest.mock import Mock

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.windows import Window
from shapely.geometry import box

from agro_predictor import config, mapbiomas
from agro_predictor.mapbiomas import (
    CLASS_MAP,
    LEGEND_VERSION,
    STATE_CLASS_MAP_OVERRIDES,
    _accept_window_points,
    _dedupe_points,
    _drop_reason,
    _selection_pool,
    _should_stop,
    class_map_for_state,
    sample_state,
    stability_years_for,
)


@pytest.fixture
def sample_state_harness(monkeypatch):
    scanned = []
    window_indices = []
    opened_urls = []

    boundary = Mock()
    boundary.to_crs.return_value = boundary
    boundary.union_all.return_value = box(10.0, -5.0, 11.0, -4.0)
    boundary.total_bounds = (10.0, -5.0, 11.0, -4.0)
    old_source = Mock()
    new_source = Mock()
    raster_sources = iter((old_source, new_source))

    monkeypatch.setattr(mapbiomas, "fetch_state_boundary", lambda uf: "boundary.json")
    monkeypatch.setattr(mapbiomas.gpd, "read_file", lambda path: boundary)

    def fake_raster_open(url):
        opened_urls.append(url)
        return next(raster_sources)

    monkeypatch.setattr(mapbiomas.rasterio, "open", fake_raster_open)

    def fake_stable_blocks(new, old, lon, lat, window_px, class_map):
        scanned.append((lon, lat))
        return ()

    original_accept_window_points = mapbiomas._accept_window_points

    def record_window_index(
        primary,
        overflow,
        primary_windows,
        label,
        points,
        window_index,
        per_window_cap,
    ):
        if label == "Forest":
            window_indices.append(window_index)
        original_accept_window_points(
            primary,
            overflow,
            primary_windows,
            label,
            points,
            window_index,
            per_window_cap,
        )

    monkeypatch.setattr(mapbiomas, "_stable_blocks_in_window", fake_stable_blocks)
    monkeypatch.setattr(mapbiomas, "_accept_window_points", record_window_index)
    return scanned, window_indices, opened_urls, old_source, new_source


def test_sample_state_runs_all_extra_region_windows_after_main_loop_stops(
    monkeypatch, caplog, sample_state_harness
):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    scanned, window_indices, _, old_source, new_source = sample_state_harness
    monkeypatch.setattr(
        mapbiomas,
        "_should_stop",
        lambda primary, per_class, windows_visited, min_windows: windows_visited >= 2,
    )
    extra_region = (20.0, -10.0, 21.0, -9.0, 3)

    frame = sample_state(
        "MS",
        "2023-09-14",
        "2024-08-28",
        max_windows=5,
        min_windows=0,
        extra_regions=(extra_region,),
        use_cache=False,
    )

    assert frame.empty
    assert frame.attrs["legend_version"] == LEGEND_VERSION
    assert len(scanned) == 5
    assert all(10.0 <= lon <= 11.0 and -5.0 <= lat <= -4.0 for lon, lat in scanned[:2])
    assert all(20.0 <= lon <= 21.0 and -10.0 <= lat <= -9.0 for lon, lat in scanned[2:])
    assert len(scanned[2:]) == extra_region[-1]
    assert window_indices[:2] == [0, 1]
    assert window_indices[2:] == [2, 3, 4]
    assert set(window_indices[:2]).isdisjoint(window_indices[2:])
    assert "extra region (20.00, -10.00, 21.00, -9.00): 3 window(s)" in caplog.text
    old_source.close.assert_called_once_with()
    new_source.close.assert_called_once_with()


def test_sample_state_without_extra_regions_scans_only_main_windows(caplog, sample_state_harness):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    scanned, window_indices, _, _, _ = sample_state_harness

    frame = sample_state(
        "MS",
        "2023-09-14",
        "2024-08-28",
        max_windows=4,
        min_windows=4,
        use_cache=False,
    )

    assert frame.empty
    assert len(scanned) == 4
    assert window_indices == [0, 1, 2, 3]
    assert "extra region" not in caplog.text


@pytest.mark.parametrize(
    ("crop_year_end", "expected"),
    [
        (2002, (2001, 2002)),
        (2026, (2023, 2024)),
        (2024, (2023, 2024)),
    ],
)
def test_stability_years_for_caps_at_latest_available(crop_year_end, expected):
    assert stability_years_for(crop_year_end) == expected


@pytest.mark.parametrize(
    ("stability_years", "expected_years"),
    [
        ((2001, 2002), (2001, 2002)),
        (None, (2023, 2024)),
    ],
)
def test_sample_state_opens_requested_stability_years(
    sample_state_harness,
    stability_years,
    expected_years,
):
    _, _, opened_urls, _, _ = sample_state_harness
    year_kwargs = {} if stability_years is None else {"stability_years": stability_years}

    frame = sample_state(
        "MS",
        "2001-09-01",
        "2002-08-31",
        max_windows=0,
        use_cache=False,
        **year_kwargs,
    )

    assert frame.empty
    assert opened_urls == [mapbiomas.MAPBIOMAS_URL.format(year=year) for year in expected_years]


def test_rr_class_map_uses_plain_class_map():
    rr_class_map = class_map_for_state("RR")

    assert rr_class_map == CLASS_MAP
    assert rr_class_map[12] == "Grassland"
    assert 41 not in rr_class_map


def test_class_map_for_state_adds_requested_optional_class():
    class_map = class_map_for_state("RS", extra_classes=("Other_Crop",))

    assert class_map[41] == "Other_Crop"
    assert set(class_map.items()) == set(CLASS_MAP.items()) | {(41, "Other_Crop")}
    assert 41 not in CLASS_MAP


def test_class_map_for_state_empty_extra_classes_preserves_default():
    assert class_map_for_state("RS", extra_classes=()) == class_map_for_state("RS") == CLASS_MAP


def test_class_map_for_state_rejects_unknown_optional_class():
    with pytest.raises(ValueError, match="Unknown optional class 'Unknown_Crop'"):
        class_map_for_state("RS", extra_classes=("Unknown_Crop",))


def test_state_class_map_lookup_is_case_insensitive():
    assert class_map_for_state("rr") == class_map_for_state("RR")


def test_state_without_override_gets_independent_class_map():
    ms_class_map = class_map_for_state("MS")

    assert ms_class_map == CLASS_MAP
    assert ms_class_map is not CLASS_MAP
    ms_class_map[12] = "Cerrado"
    assert CLASS_MAP[12] == "Grassland"


def test_state_class_map_override_does_not_mutate_global_map():
    class_map_for_state("RR")

    assert CLASS_MAP[12] == "Grassland"


def test_state_class_map_overrides_are_empty_by_default():
    assert STATE_CLASS_MAP_OVERRIDES == {}


def test_cotton_is_not_a_training_class():
    assert 62 not in CLASS_MAP


def test_forest_formation_subtypes_map_to_forest():
    assert CLASS_MAP[5] == "Forest"
    assert CLASS_MAP[6] == "Forest"


def test_legend_version():
    assert LEGEND_VERSION == "mb-c10-v3"


def test_bare_class_ids_are_registered():
    assert CLASS_MAP[23] == "Bare"
    assert CLASS_MAP[25] == "Bare"
    assert CLASS_MAP[29] == "Bare"
    assert all(label in config.CLASS_NAMES for label in CLASS_MAP.values())


def _sample_pools():
    return {"Pasture": []}, {"Pasture": []}, {"Pasture": set()}


def test_accept_window_points_caps_primary_and_records_overflow_provenance():
    primary, overflow, primary_windows = _sample_pools()
    points = [(float(index), -20.0) for index in range(6)]

    _accept_window_points(primary, overflow, primary_windows, "Pasture", points, 7, 2)

    assert primary["Pasture"] == [(0.0, -20.0, 7), (1.0, -20.0, 7)]
    assert overflow["Pasture"] == [
        (2.0, -20.0, 7),
        (3.0, -20.0, 7),
    ]
    retained = primary["Pasture"] + overflow["Pasture"]
    assert (4.0, -20.0, 7) not in retained
    assert (5.0, -20.0, 7) not in retained


def test_selection_pool_does_not_use_overflow_when_primary_is_full():
    primary = [(0.0, 0.0, index) for index in range(5)]
    overflow = [(1.0, 1.0, 10)]

    pool, used_overflow = _selection_pool(primary, overflow, per_class=5)

    assert pool == primary
    assert used_overflow == []


def test_selection_pool_top_up_is_deterministic_by_window_then_insertion_order():
    primary = [(0.0, 0.0, 0), (0.1, 0.1, 0)]
    overflow = [
        (3.0, 3.0, 3),
        (1.0, 1.0, 1),
        (1.1, 1.1, 1),
        (2.0, 2.0, 2),
    ]

    first = _selection_pool(primary, overflow, per_class=5)
    second = _selection_pool(primary, overflow, per_class=5)

    assert first == second
    assert first[1] == [
        (1.0, 1.0, 1),
        (1.1, 1.1, 1),
        (2.0, 2.0, 2),
    ]
    assert first[0] == [*primary, *first[1]]


def test_dedupe_points_preserves_first_provenance_and_order():
    points = [
        (10.0, -20.0, 2),
        (11.0, -21.0, 3),
        (10.0, -20.0, 8),
        (12.0, -22.0, 4),
        (11.0, -21.0, 9),
    ]

    assert _dedupe_points(points) == [
        (10.0, -20.0, 2),
        (11.0, -21.0, 3),
        (12.0, -22.0, 4),
    ]


def test_accept_window_points_caps_each_pool_per_window_without_overall_limit():
    primary, overflow, primary_windows = _sample_pools()
    per_window_cap = 2
    window_count = 20

    for window_index in range(window_count):
        points = [(float(index), float(window_index)) for index in range(10)]
        primary_before = len(primary["Pasture"])
        overflow_before = len(overflow["Pasture"])
        _accept_window_points(
            primary,
            overflow,
            primary_windows,
            "Pasture",
            points,
            window_index,
            per_window_cap,
        )
        assert len(primary["Pasture"]) - primary_before <= per_window_cap
        assert len(overflow["Pasture"]) - overflow_before <= per_window_cap

    assert len(primary["Pasture"]) == window_count * per_window_cap
    assert len(overflow["Pasture"]) == window_count * per_window_cap


def test_accept_window_points_tracks_primary_windows_not_overflow_points():
    primary, overflow, primary_windows = _sample_pools()

    _accept_window_points(
        primary,
        overflow,
        primary_windows,
        "Pasture",
        [(0.0, 0.0), (0.1, 0.1), (0.2, 0.2)],
        4,
        1,
    )
    _accept_window_points(
        primary,
        overflow,
        primary_windows,
        "Pasture",
        [(1.0, 1.0), (1.1, 1.1)],
        9,
        1,
    )
    _accept_window_points(
        primary,
        overflow,
        primary_windows,
        "Pasture",
        [(2.0, 2.0)],
        12,
        1,
    )

    assert primary_windows["Pasture"] == {4, 9, 12}
    assert {point[2] for point in overflow["Pasture"]} == {4, 9}


def test_class_ids_with_same_label_share_pools_and_caps():
    class_3_label = CLASS_MAP[3]
    class_5_label = CLASS_MAP[5]
    assert class_3_label == class_5_label == "Forest"

    primary = {class_3_label: []}
    overflow = {class_3_label: []}
    primary_windows = {class_3_label: set()}

    window_points = {class_3_label: []}
    window_points[class_3_label].extend([(3.0, 0.0), (3.1, 0.0), (3.2, 0.0)])
    window_points[class_5_label].extend([(5.0, 0.0), (5.1, 0.0)])
    _accept_window_points(
        primary,
        overflow,
        primary_windows,
        class_3_label,
        window_points["Forest"],
        7,
        2,
    )

    assert primary["Forest"] == [(3.0, 0.0, 7), (3.1, 0.0, 7)]
    assert overflow["Forest"] == [(3.2, 0.0, 7), (5.0, 0.0, 7)]
    assert (5.1, 0.0, 7) not in primary["Forest"] + overflow["Forest"]
    assert primary_windows["Forest"] == {7}


def test_accept_window_points_keeps_collecting_after_reaching_per_class():
    per_class = 5
    primary = {"Pasture": [(float(index), 0.0, index) for index in range(per_class)]}
    overflow = {"Pasture": []}
    primary_windows = {"Pasture": set(range(per_class))}

    _accept_window_points(
        primary,
        overflow,
        primary_windows,
        "Pasture",
        [(10.0, 1.0), (11.0, 1.0), (12.0, 1.0), (13.0, 1.0)],
        99,
        2,
    )

    assert len(primary["Pasture"]) == per_class + 2
    assert primary["Pasture"][-2:] == [(10.0, 1.0, 99), (11.0, 1.0, 99)]
    assert overflow["Pasture"] == [(12.0, 1.0, 99), (13.0, 1.0, 99)]
    assert 99 in primary_windows["Pasture"]


def test_should_stop_only_after_pools_are_full_and_minimum_windows_visited():
    not_full = {"Forest": [(0.0, 0.0, 0)], "Pasture": []}
    full = {"Forest": [(0.0, 0.0, 0)], "Pasture": [(1.0, 1.0, 0)]}

    assert not _should_stop(not_full, per_class=1, windows_visited=100, min_windows=40)
    assert not _should_stop(full, per_class=1, windows_visited=39, min_windows=40)
    assert _should_stop(full, per_class=1, windows_visited=40, min_windows=40)


def test_drop_reason_rejects_71_points_from_one_window():
    pool = [(float(index), 0.0, 0) for index in range(71)]

    reason = _drop_reason(pool)

    assert reason is not None
    assert "71" in reason
    assert "1 window" in reason


def test_drop_reason_rejects_100_points_from_two_windows():
    pool = [(float(index), 0.0, index % 2) for index in range(100)]

    assert _drop_reason(pool) is not None


def test_drop_reason_keeps_85_points_from_three_windows():
    pool = [(float(index), 0.0, index % 3) for index in range(85)]

    assert _drop_reason(pool) is None


def test_drop_reason_keeps_exact_minimums():
    pool = [(float(index), 0.0, index % 3) for index in range(80)]

    assert _drop_reason(pool) is None


def test_dedupe_points_runs_before_viability_check():
    unique_points = [(float(index), -20.0, index % 3) for index in range(79)]
    pool = [
        *unique_points,
        (0.0, -20.0, 7),
        (1.0, -20.0, 8),
    ]

    assert _drop_reason(pool) is None
    assert _drop_reason(_dedupe_points(pool)) is not None


def test_drop_reason_accepts_custom_thresholds():
    pool = [(float(index), 0.0, 0) for index in range(31)]

    assert _drop_reason(pool, min_samples=30, min_windows=1) is None


def test_stable_blocks_vectorization_preserves_old_output_order_and_values():
    class FakeRaster:
        def __init__(self, values):
            self.values = values
            self.height, self.width = values.shape
            self.transform = Affine.translation(-60.0, -10.0) * Affine.scale(0.01, -0.01)

        def index(self, lon, lat):
            return rasterio.transform.rowcol(self.transform, lon, lat)

        def read(self, band, *, window):
            assert band == 1
            row = int(window.row_off)
            col = int(window.col_off)
            return self.values[
                row : row + int(window.height),
                col : col + int(window.width),
            ]

        def xy(self, row, col):
            return rasterio.transform.xy(self.transform, row, col)

    def old_stable_blocks_in_window(new_src, old_src, lon, lat, window_px, class_map):
        row, col = new_src.index(lon, lat)
        row = max(0, min(row, new_src.height - window_px))
        col = max(0, min(col, new_src.width - window_px))
        window = Window(col, row, window_px, window_px)
        a_new = new_src.read(1, window=window)
        a_old = old_src.read(1, window=window)

        side = (window_px // mapbiomas.BLOCK) * mapbiomas.BLOCK
        blocks_new = a_new[:side, :side].reshape(
            side // mapbiomas.BLOCK,
            mapbiomas.BLOCK,
            side // mapbiomas.BLOCK,
            mapbiomas.BLOCK,
        )
        blocks_old = a_old[:side, :side].reshape(
            side // mapbiomas.BLOCK,
            mapbiomas.BLOCK,
            side // mapbiomas.BLOCK,
            mapbiomas.BLOCK,
        )
        first = blocks_new[:, :1, :, :1]
        uniform = (blocks_new == first).all(axis=(1, 3)) & (blocks_old == first).all(axis=(1, 3))
        classes = blocks_new[:, 0, :, 0]

        for class_id, label in class_map.items():
            for block_row, block_col in zip(
                *np.nonzero(uniform & (classes == class_id)), strict=True
            ):
                center_row = row + block_row * mapbiomas.BLOCK + mapbiomas.BLOCK // 2
                center_col = col + block_col * mapbiomas.BLOCK + mapbiomas.BLOCK // 2
                x, y = new_src.xy(center_row, center_col)
                yield label, (x, y)

    rng = np.random.default_rng(20260902)
    codes = np.array([3, 4, 5, 12, 15, 39, 62, 99], dtype=np.uint8)
    block_codes = rng.choice(codes, size=(8, 8))
    block_codes[0, : len(codes)] = codes
    new_values = np.repeat(np.repeat(block_codes, mapbiomas.BLOCK, axis=0), mapbiomas.BLOCK, axis=1)
    old_values = new_values.copy()
    old_values[mapbiomas.BLOCK + 1, mapbiomas.BLOCK + 1] = 255
    old_values[5 * mapbiomas.BLOCK + 2, 3 * mapbiomas.BLOCK + 2] = 255
    class_map = {15: "Pasture", 3: "Forest", 39: "Soybean", 4: "Cerrado", 12: "Grassland"}

    actual = list(
        mapbiomas._stable_blocks_in_window(
            FakeRaster(new_values),
            FakeRaster(old_values),
            -59.99,
            -10.01,
            64,
            class_map,
        )
    )
    expected = list(
        old_stable_blocks_in_window(
            FakeRaster(new_values),
            FakeRaster(old_values),
            -59.99,
            -10.01,
            64,
            class_map,
        )
    )

    assert actual == expected
    assert actual
