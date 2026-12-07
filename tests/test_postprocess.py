import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds, rowcol
from rasterio.warp import transform, transform_bounds
from shapely.geometry import box

from agro_predictor import config, mapbiomas, postprocess
from conftest import PIXEL_SIZE, RASTER_CRS, TRANSFORM

LABELS = ("Cerrado", "Forest", "Urban")
MAX_DISTANCE_M = 231.66


def _probabilities(shape, *, runner_up_code=1):
    probabilities = np.full((len(LABELS), *shape), 0.1, dtype=np.float32)
    probabilities[runner_up_code - 1] = 0.8
    probabilities[2] = 0.95
    return probabilities


def _write_builtup_raster(
    path: Path,
    shape: tuple[int, int],
    *,
    radius_px: int,
    builtup_cells: tuple[tuple[int, int], ...] = (),
    code: int = postprocess.BUILTUP_CODE,
    cell_codes: tuple[int, ...] | None = None,
) -> Path:
    height, width = shape
    padded_transform = TRANSFORM * rasterio.Affine.translation(-radius_px, -radius_px)
    padded_height = height + 2 * radius_px
    padded_width = width + 2 * radius_px
    left = padded_transform.c
    top = padded_transform.f
    right = left + padded_width * PIXEL_SIZE
    bottom = top - padded_height * PIXEL_SIZE
    geographic_bounds = transform_bounds(
        RASTER_CRS,
        "EPSG:4326",
        left,
        bottom,
        right,
        top,
    )

    native_height = padded_height * 8
    native_width = padded_width * 8
    native_transform = from_bounds(
        *geographic_bounds,
        width=native_width,
        height=native_height,
    )
    data = np.zeros((native_height, native_width), dtype=np.uint8)
    if cell_codes is None:
        cell_codes = (code,) * len(builtup_cells)
    for (tile_row, tile_column), cell_code in zip(builtup_cells, cell_codes, strict=True):
        x, y = TRANSFORM * (tile_column + 0.15, tile_row + 0.15)
        longitude, latitude = transform(
            RASTER_CRS,
            "EPSG:4326",
            [x],
            [y],
        )
        native_row, native_column = rowcol(
            native_transform,
            longitude[0],
            latitude[0],
        )
        data[native_row, native_column] = cell_code

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=native_height,
        width=native_width,
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=native_transform,
        nodata=0,
    ) as destination:
        destination.write(data, 1)
    return path


def _class_path(run_dir: Path) -> Path:
    return next(run_dir.glob("TERRA_MODIS_*_class_*.tif"))


def _dilate_reference_naive(mask: np.ndarray, iterations: int) -> np.ndarray:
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


@pytest.mark.parametrize("iterations", range(10))
def test_dilate_matches_naive_reference(iterations):
    rng = np.random.default_rng(20240902)
    masks = [rng.random(shape) < 0.35 for shape in ((1, 1), (3, 5), (7, 7), (11, 9))]
    masks.extend(
        [
            np.zeros((5, 7), dtype=bool),
            np.ones((5, 7), dtype=bool),
        ]
    )
    for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        corner_mask = np.zeros((5, 7), dtype=bool)
        corner_mask[corner] = True
        masks.append(corner_mask)

    for mask in masks:
        np.testing.assert_array_equal(
            postprocess._dilate(mask, iterations),
            _dilate_reference_naive(mask, iterations),
        )


def test_dilate_zero_iterations_returns_boolean_copy():
    mask = np.array([[True, False], [False, True]])

    result = postprocess._dilate(mask, 0)

    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, mask)
    result[0, 0] = False
    assert mask[0, 0]


def test_default_footprint_year_is_derived_from_crop_year_and_mapbiomas():
    expected = mapbiomas.stability_years_for(config.crop_year_end(config.CROP_YEAR_END))[1]

    assert postprocess.default_footprint_year() == expected


def test_compute_state_prior_normalizes_mapped_codes_only(monkeypatch, tmp_path):
    boundary_path = tmp_path / "xx_boundary.geojson"
    gpd.GeoDataFrame(
        {"name": ["test"]},
        geometry=[box(0, 0, 4, 4)],
        crs="EPSG:4326",
    ).to_file(boundary_path, driver="GeoJSON")
    monkeypatch.setattr(postprocess, "fetch_state_boundary", lambda uf: boundary_path)

    land_cover = np.array(
        [
            [3, 3, 4, 30],
            [3, 4, 4, 30],
            [24, 24, 0, 30],
            [24, 20, 20, 30],
        ],
        dtype=np.uint8,
    )
    raster_path = tmp_path / "mapbiomas.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype=land_cover.dtype,
        crs="EPSG:4326",
        transform=from_bounds(0, 0, 4, 4, width=4, height=4),
        nodata=0,
    ) as destination:
        destination.write(land_cover, 1)

    opened = []

    def fake_mapbiomas_open(path):
        opened.append(path)
        return rasterio.open(raster_path)

    prior = postprocess.compute_state_prior(
        "XX",
        2024,
        mapbiomas_open=fake_mapbiomas_open,
        decimation=1,
    )

    assert opened == [postprocess.MAPBIOMAS_URL.format(year=2024)]
    assert prior == pytest.approx(
        {
            "Forest": 3 / 11,
            "Cerrado": 3 / 11,
            "Sugarcane": 2 / 11,
            "Urban": 3 / 11,
        }
    )
    assert sum(prior.values()) == pytest.approx(1.0)


def test_benchmark_state_prior_sums_subtypes_and_used_by_compute_state_prior(monkeypatch, tmp_path):
    benchmark_path = tmp_path / "mapbiomas_state_series.json"
    benchmark_path.write_text(
        json.dumps(
            {
                "series": {
                    "Forest": {"MS": {"2024": 50.0}},
                    "Mangrove": {"MS": {"2024": 5.0}},
                    "Floodable_Forest": {"MS": {"2024": 5.0}},
                    "Pasture": {"MS": {"2024": 30.0}},
                    "Beach_Dune": {"MS": {"2024": 4.0}},
                    "Rocky": {"MS": {"2024": 6.0}},
                    "Mining": {"MS": {"2024": 99.0}},
                    "Other_Temporary_Crop": {"MS": {"2024": 20.0}},
                }
            }
        ),
        encoding="utf-8",
    )

    prior = postprocess.benchmark_state_prior("ms", 2024, benchmark_path=benchmark_path)
    assert prior == pytest.approx({"Forest": 0.6, "Pasture": 0.3, "Bare": 0.1})
    assert "Other_Crop" not in prior

    prior_with_extra = postprocess.benchmark_state_prior(
        "MS", 2024, benchmark_path=benchmark_path, extra_classes=("Other_Crop",)
    )
    assert prior_with_extra == pytest.approx(
        {"Forest": 0.5, "Pasture": 0.25, "Bare": 10.0 / 120.0, "Other_Crop": 20.0 / 120.0}
    )

    def fail_boundary(_uf):
        raise AssertionError(
            "network/boundary read should not run when benchmark covers (uf, year)"
        )

    monkeypatch.setattr(postprocess, "fetch_state_boundary", fail_boundary)
    assert postprocess.compute_state_prior(
        "MS", 2024, benchmark_path=benchmark_path
    ) == pytest.approx(prior)
    assert postprocess.benchmark_state_prior("MS", 1999, benchmark_path=benchmark_path) == {}


def test_apply_class_prior_tau_zero_is_exact_noop(make_run_dir):
    run_dir = make_run_dir(labels=LABELS)
    class_path = _class_path(run_dir)
    original_bytes = class_path.read_bytes()

    stats = postprocess.apply_class_prior(
        run_dir,
        prior={"Cerrado": 0.001, "Forest": 0.001, "Urban": 0.998},
        tau=0,
    )

    assert class_path.read_bytes() == original_bytes
    assert stats["pixels_changed"] == 0
    assert stats["changes"] == {}
    assert stats["per_tile"] == {class_path.name: {"pixels_changed": 0, "changes": {}}}


def test_apply_class_prior_reclassifies_weighted_argmax_and_preserves_nodata(make_run_dir):
    class_data = np.array(
        [
            [1, 1, 2, 255],
            [1, 2, 2, 255],
            [3, 3, 2, 255],
            [3, 3, 3, 255],
        ],
        dtype=np.uint8,
    )
    probabilities = np.full((len(LABELS), *class_data.shape), 0.05, dtype=np.float32)
    for code in range(1, len(LABELS) + 1):
        probabilities[code - 1, class_data == code] = 0.8
    probabilities[:, 0, 0] = (0.45, 0.40, 0.15)
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=probabilities,
    )
    class_path = _class_path(run_dir)

    stats = postprocess.apply_class_prior(
        run_dir,
        prior={"Cerrado": 0.1, "Forest": 0.7, "Urban": 0.2},
        tau=1,
    )

    with rasterio.open(class_path) as source:
        result = source.read(1)
    expected = class_data.copy()
    expected[0, 0] = 2
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[:, -1], class_data[:, -1])
    assert stats["pixels_changed"] == 1
    assert stats["changes"] == {"Cerrado->Forest": 1}
    assert stats["per_tile"] == {
        class_path.name: {
            "pixels_changed": 1,
            "changes": {"Cerrado->Forest": 1},
        }
    }
    assert json.loads((run_dir / "prior_constraint.json").read_text()) == stats


def test_apply_class_prior_without_probability_raster_writes_zero_stats(make_run_dir):
    run_dir = make_run_dir(labels=LABELS)
    class_path = _class_path(run_dir)
    postprocess._probability_path(class_path).unlink()

    stats = postprocess.apply_class_prior(
        run_dir,
        prior={"Cerrado": 0.2, "Forest": 0.3, "Urban": 0.5},
        tau=1,
    )

    assert stats["pixels_changed"] == 0
    assert stats["changes"] == {}
    assert stats["per_tile"] == {}
    assert json.loads((run_dir / "prior_constraint.json").read_text()) == stats


def test_runner_up_classes_uses_prior_weights(make_run_dir):
    probabilities = _probabilities((4, 4), runner_up_code=1)
    probabilities[:, 0, 0] = (0.45, 0.40, 0.95)
    run_dir = make_run_dir(labels=LABELS, probability_data=probabilities)
    probability_path = postprocess._probability_path(_class_path(run_dir))
    candidates = np.zeros((4, 4), dtype=bool)
    candidates[0, 0] = True

    indexes, unweighted = postprocess._runner_up_classes(
        probability_path,
        candidates,
        excluded_code=3,
        class_count=3,
    )
    weighted_indexes, weighted = postprocess._runner_up_classes(
        probability_path,
        candidates,
        excluded_code=3,
        class_count=3,
        prior={1: 0.1, 2: 0.8, 3: 0.1},
        tau=1,
    )

    np.testing.assert_array_equal(indexes, [0])
    np.testing.assert_array_equal(weighted_indexes, indexes)
    np.testing.assert_array_equal(unweighted, [1])
    np.testing.assert_array_equal(weighted, [2])


def test_far_urban_pixels_use_bayes_runner_up_while_near_pixels_are_kept(
    make_run_dir,
    tmp_path,
):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[0, 0] = 3
    class_data[3, 3] = 3
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=_probabilities(class_data.shape, runner_up_code=1),
    )
    builtup = _write_builtup_raster(
        tmp_path / "builtup.tif",
        class_data.shape,
        radius_px=1,
        builtup_cells=((0, 0),),
    )

    stats = postprocess.constrain_urban(
        run_dir,
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=builtup,
    )

    assert stats == {
        "urban_code": 3,
        "max_distance_m": MAX_DISTANCE_M,
        "reclassified_pixels": 1,
        "kept_pixels": 1,
        "unresolved_pixels": 0,
        "per_target_class": {"Cerrado": 1},
        "tiles": [{"tile": _class_path(run_dir).name, "reclassified": 1}],
    }
    with rasterio.open(_class_path(run_dir)) as source:
        result = source.read(1)
    assert result[0, 0] == 3
    assert result[3, 3] == 1
    np.testing.assert_array_equal(result[class_data != 3], class_data[class_data != 3])


def test_builtup_just_outside_tile_protects_edge_urban_pixel(make_run_dir, tmp_path):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[2, 0] = 3
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=_probabilities(class_data.shape),
    )
    builtup = _write_builtup_raster(
        tmp_path / "outside-builtup.tif",
        class_data.shape,
        radius_px=1,
        builtup_cells=((2, -1),),
    )

    stats = postprocess.constrain_urban(
        run_dir,
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=builtup,
    )

    assert stats["kept_pixels"] == 1
    assert stats["reclassified_pixels"] == 0
    assert stats["unresolved_pixels"] == 0
    assert stats["tiles"] == [{"tile": _class_path(run_dir).name, "reclassified": 0}]
    with rasterio.open(_class_path(run_dir)) as source:
        assert source.read(1)[2, 0] == 3


def test_no_urban_legend_is_zeroed_noop_and_preserves_class_raster(make_run_dir):
    run_dir = make_run_dir(labels=("Cerrado", "Forest", "Pasture"))
    class_path = _class_path(run_dir)
    original_bytes = class_path.read_bytes()

    stats = postprocess.constrain_urban(
        run_dir,
        max_distance_m=1000.0,
        builtup_raster=run_dir / "does-not-exist.tif",
    )

    assert stats == {
        "urban_code": None,
        "max_distance_m": 1000.0,
        "reclassified_pixels": 0,
        "kept_pixels": 0,
        "unresolved_pixels": 0,
        "per_target_class": {},
        "tiles": [],
    }
    assert class_path.read_bytes() == original_bytes
    assert json.loads((run_dir / "urban_constraint.json").read_text()) == stats


def test_probs_raster_is_used_when_bayes_raster_is_absent(make_run_dir, tmp_path):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[3, 3] = 3
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=_probabilities(class_data.shape, runner_up_code=2),
        probability_kind="probs",
    )
    builtup = _write_builtup_raster(
        tmp_path / "empty-builtup.tif",
        class_data.shape,
        radius_px=1,
    )

    stats = postprocess.constrain_urban(
        run_dir,
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=builtup,
    )

    assert stats["reclassified_pixels"] == 1
    assert stats["per_target_class"] == {"Forest": 1}
    with rasterio.open(_class_path(run_dir)) as source:
        assert source.read(1)[3, 3] == 2


def test_probability_nodata_leaves_urban_pixel_unresolved(make_run_dir, tmp_path):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[3, 3] = 3
    probabilities = _probabilities(class_data.shape)
    probabilities[2, 3, 3] = -9999.0
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=probabilities,
        probability_nodata=-9999.0,
    )
    builtup = _write_builtup_raster(
        tmp_path / "empty-builtup.tif",
        class_data.shape,
        radius_px=1,
    )

    stats = postprocess.constrain_urban(
        run_dir,
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=builtup,
    )

    assert stats["reclassified_pixels"] == 0
    assert stats["unresolved_pixels"] == 1
    assert stats["per_target_class"] == {}
    with rasterio.open(_class_path(run_dir)) as source:
        assert source.read(1)[3, 3] == 3


def test_urban_constraint_json_matches_returned_stats(make_run_dir):
    run_dir = make_run_dir(labels=("Cerrado", "Forest", "Pasture"))

    stats = postprocess.constrain_urban(run_dir, max_distance_m=1250.0)

    payload = json.loads((run_dir / "urban_constraint.json").read_text(encoding="utf-8"))
    assert payload == stats


@pytest.mark.parametrize(
    ("footprint_year", "expected_year"),
    [
        (None, 2024),
        (2002, 2002),
        (2026, 2024),
    ],
)
def test_constrain_urban_opens_resolved_footprint_year(
    make_run_dir,
    monkeypatch,
    tmp_path,
    footprint_year,
    expected_year,
):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[3, 3] = 3
    run_dir = make_run_dir(
        labels=LABELS,
        class_data=class_data,
        probability_data=_probabilities(class_data.shape),
    )
    builtup = _write_builtup_raster(
        tmp_path / "offline-builtup.tif",
        class_data.shape,
        radius_px=1,
    )
    url_template = "mock://mapbiomas/brazil_coverage_{year}.tif"
    expected_url = url_template.format(year=expected_year)
    opened_urls = []
    original_open = rasterio.open

    def fake_raster_open(path, *args, **kwargs):
        if path == expected_url:
            opened_urls.append(path)
            return original_open(builtup, *args, **kwargs)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(mapbiomas, "MAPBIOMAS_URL", url_template)
    monkeypatch.setattr(postprocess.rasterio, "open", fake_raster_open)
    year_kwargs = {} if footprint_year is None else {"footprint_year": footprint_year}

    postprocess.constrain_urban(
        run_dir,
        max_distance_m=MAX_DISTANCE_M,
        **year_kwargs,
    )

    assert opened_urls == [expected_url]


def test_load_end_year_reads_full_manifest_and_handles_legacy_or_missing_dirs(
    make_run_dir,
    tmp_path,
):
    full_run = make_run_dir(name="full", end="2002-08-31")
    short_run = make_run_dir(name="short", short_form=True)

    assert postprocess._load_end_year(full_run) == 2002
    assert postprocess._load_end_year(short_run) is None
    assert postprocess._load_end_year(tmp_path / "missing") is None


def test_sugarcane_footprint_keeps_near_pixels_and_reclassifies_far_pixels(
    make_run_dir,
    tmp_path,
):
    labels = ("Cerrado", "Forest", "Sugarcane")
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[0, 0] = 3
    class_data[3, 3] = 3
    run_dir = make_run_dir(
        labels=labels,
        class_data=class_data,
        probability_data=_probabilities(class_data.shape, runner_up_code=1),
    )
    footprint = _write_builtup_raster(
        tmp_path / "sugarcane-footprint.tif",
        class_data.shape,
        radius_px=1,
        builtup_cells=((0, 0),),
        code=20,
    )

    stats = postprocess.constrain_to_footprint(
        run_dir,
        class_name="Sugarcane",
        mapbiomas_codes={20},
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=footprint,
    )

    assert stats == {
        "urban_code": 3,
        "max_distance_m": MAX_DISTANCE_M,
        "reclassified_pixels": 1,
        "kept_pixels": 1,
        "unresolved_pixels": 0,
        "per_target_class": {"Cerrado": 1},
        "tiles": [{"tile": _class_path(run_dir).name, "reclassified": 1}],
        "class_name": "Sugarcane",
        "mapbiomas_codes": [20],
    }
    assert list(stats)[-2:] == ["class_name", "mapbiomas_codes"]
    assert json.loads((run_dir / "sugarcane_constraint.json").read_text()) == stats
    with rasterio.open(_class_path(run_dir)) as source:
        result = source.read(1)
    assert result[0, 0] == 3
    assert result[3, 3] == 1
    np.testing.assert_array_equal(result[class_data != 3], class_data[class_data != 3])


def test_multiple_mapbiomas_codes_protect_pixels_near_either_footprint(
    make_run_dir,
    tmp_path,
):
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[0, 0] = 3
    class_data[0, 3] = 3
    class_data[3, 3] = 3
    run_dir = make_run_dir(
        labels=("Cerrado", "Forest", "Sugarcane"),
        class_data=class_data,
        probability_data=_probabilities(class_data.shape),
    )
    footprint = _write_builtup_raster(
        tmp_path / "multi-code-footprint.tif",
        class_data.shape,
        radius_px=1,
        builtup_cells=((0, 0), (3, 3)),
        cell_codes=(20, 21),
    )

    stats = postprocess.constrain_to_footprint(
        run_dir,
        class_name="Sugarcane",
        mapbiomas_codes={21, 20},
        max_distance_m=MAX_DISTANCE_M,
        builtup_raster=footprint,
    )

    assert stats["kept_pixels"] == 2
    assert stats["reclassified_pixels"] == 1
    assert stats["mapbiomas_codes"] == [20, 21]
    with rasterio.open(_class_path(run_dir)) as source:
        result = source.read(1)
    assert result[0, 0] == 3
    assert result[3, 3] == 3
    assert result[0, 3] == 1


def test_missing_footprint_class_is_noop_and_writes_generic_stats(make_run_dir):
    run_dir = make_run_dir(labels=("Cerrado", "Forest", "Pasture"))
    class_path = _class_path(run_dir)
    original_bytes = class_path.read_bytes()

    stats = postprocess.constrain_to_footprint(
        run_dir,
        class_name="Sugarcane",
        mapbiomas_codes={21, 20},
        max_distance_m=5000.0,
        builtup_raster=run_dir / "does-not-exist.tif",
    )

    assert stats == {
        "urban_code": None,
        "max_distance_m": 5000.0,
        "reclassified_pixels": 0,
        "kept_pixels": 0,
        "unresolved_pixels": 0,
        "per_target_class": {},
        "tiles": [],
        "class_name": "Sugarcane",
        "mapbiomas_codes": [20, 21],
    }
    assert class_path.read_bytes() == original_bytes
    assert json.loads((run_dir / "sugarcane_constraint.json").read_text()) == stats


def test_constrain_footprints_matches_direct_calls_and_applies_overrides(
    make_run_dir,
    monkeypatch,
    tmp_path,
):
    labels = ("Cerrado", "Urban", "Sugarcane")
    class_data = np.ones((4, 4), dtype=np.uint8)
    class_data[0, 0] = 2
    class_data[3, 3] = 3
    probability_data = _probabilities(class_data.shape)
    batch_run = make_run_dir(
        name="batch",
        labels=labels,
        class_data=class_data,
        probability_data=probability_data,
    )
    direct_run = make_run_dir(
        name="direct",
        labels=labels,
        class_data=class_data,
        probability_data=probability_data,
    )
    footprint = _write_builtup_raster(
        tmp_path / "batch-footprint.tif",
        class_data.shape,
        radius_px=9,
        builtup_cells=((0, 0), (3, 3)),
        cell_codes=(postprocess.BUILTUP_CODE, 20),
    )
    monkeypatch.setattr(mapbiomas, "MAPBIOMAS_URL", str(footprint))
    overrides = {"Sugarcane": ({20, 21}, 999.0)}

    direct_results = {}
    for class_name in postprocess.FOOTPRINT_DEFAULTS:
        codes, max_distance_m = overrides.get(
            class_name,
            postprocess.FOOTPRINT_DEFAULTS[class_name],
        )
        direct_results[class_name] = postprocess.constrain_to_footprint(
            direct_run,
            class_name=class_name,
            mapbiomas_codes=codes,
            max_distance_m=max_distance_m,
            builtup_raster=footprint,
        )

    results = postprocess.constrain_footprints(batch_run, overrides=overrides)

    assert tuple(results) == ("Urban", "Sugarcane", "Coffee", "Rice")
    assert results == direct_results
    assert results["Sugarcane"]["mapbiomas_codes"] == [20, 21]
    assert results["Sugarcane"]["max_distance_m"] == 999.0
    for class_name in ("Urban", "Coffee", "Rice"):
        codes, max_distance_m = postprocess.FOOTPRINT_DEFAULTS[class_name]
        assert results[class_name]["mapbiomas_codes"] == sorted(codes)
        assert results[class_name]["max_distance_m"] == max_distance_m
    for class_name, stats in results.items():
        stats_path = batch_run / f"{class_name.lower()}_constraint.json"
        assert json.loads(stats_path.read_text()) == stats


def test_constrain_footprints_loads_saved_prior_unless_explicitly_overridden(
    make_run_dir,
    monkeypatch,
):
    run_dir = make_run_dir(labels=LABELS)
    saved_prior = {"Cerrado": 0.2, "Forest": 0.7, "Urban": 0.1}
    (run_dir / "prior_constraint.json").write_text(
        json.dumps({"prior": saved_prior, "tau": 0.6}),
        encoding="utf-8",
    )
    calls = []

    def record_constraint(path, **kwargs):
        calls.append((path, kwargs))
        return {"reclassified_pixels": 0}

    monkeypatch.setattr(postprocess, "constrain_to_footprint", record_constraint)

    postprocess.constrain_footprints(run_dir, classes=("Urban",))
    explicit_prior = {"Cerrado": 0.9, "Forest": 0.05, "Urban": 0.05}
    postprocess.constrain_footprints(
        run_dir,
        classes=("Urban",),
        prior=explicit_prior,
        tau=0.25,
    )

    assert calls[0][0] == run_dir
    assert calls[0][1]["prior"] == saved_prior
    assert calls[0][1]["tau"] == 0.6
    assert calls[1][1]["prior"] is explicit_prior
    assert calls[1][1]["tau"] == 0.25
