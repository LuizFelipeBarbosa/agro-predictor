import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds, rowcol
from rasterio.warp import transform, transform_bounds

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
    for tile_row, tile_column in builtup_cells:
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
        data[native_row, native_column] = postprocess.BUILTUP_CODE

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
