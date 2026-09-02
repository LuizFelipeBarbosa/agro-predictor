import logging
import shutil

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import from_bounds, from_origin

from agro_predictor.timelapse.composite import build_month_composite, verify_composite
from agro_predictor.timelapse.grid import BRAZIL_ALBERS_PROJ4, GridSpec

MONTH = "2025-01"
DATE_ONE = "2025-01-01"
DATE_TWO = "2025-01-17"


@pytest.fixture
def grid():
    crs = CRS.from_proj4(BRAZIL_ALBERS_PROJ4)
    return GridSpec(
        grid_id="test-grid",
        crs_wkt=crs.to_wkt(),
        transform=from_origin(-15_000, 15_000, 250, 250),
        width=120,
        height=100,
    )


def _write_tile(
    cache_dir,
    grid,
    tile,
    band,
    date,
    data,
    *,
    row=0,
    col=0,
    crs=None,
    transform=None,
    nodata=None,
):
    path = cache_dir / f"TERRA_MODIS_{tile}_{band}_{date}.tif"
    transform = transform or grid.transform * Affine.translation(col, row)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=data.dtype,
        crs=crs or CRS.from_wkt(grid.crs_wkt),
        transform=transform,
        nodata=nodata,
    ) as dataset:
        dataset.write(data, 1)
    return path


def _write_evi_with_reliability(
    cache_dir,
    grid,
    tile,
    date,
    evi,
    reliability,
    *,
    row=0,
    col=0,
):
    _write_tile(
        cache_dir,
        grid,
        tile,
        "EVI",
        date,
        np.asarray(evi, dtype=np.int16),
        row=row,
        col=col,
        nodata=grid.nodata,
    )
    _write_tile(
        cache_dir,
        grid,
        tile,
        "pixel_reliability",
        date,
        np.asarray(reliability, dtype=np.int16),
        row=row,
        col=col,
    )


def test_max_across_dates_stats_profile_and_verification(tmp_path, grid):
    first = np.array(
        [[100, 500, grid.nodata], [900, 200, 300]],
        dtype=np.int16,
    )
    second = np.array(
        [[400, 300, 700], [800, grid.nodata, 600]],
        dtype=np.int16,
    )
    reliable = np.zeros(first.shape, dtype=np.int16)
    _write_evi_with_reliability(
        tmp_path, grid, "tile_with_underscores", DATE_ONE, first, reliable, row=8, col=9
    )
    _write_evi_with_reliability(
        tmp_path, grid, "tile_with_underscores", DATE_TWO, second, reliable, row=8, col=9
    )
    destination = tmp_path / "composite.tif"

    stats = build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        output = dataset.read(1)
        assert np.array_equal(
            output[8:10, 9:12],
            np.array([[400, 500, 700], [900, 200, 600]], dtype=np.int16),
        )
        assert dataset.dtypes == ("int16",)
        assert dataset.nodata == grid.nodata
        assert dataset.crs == CRS.from_wkt(grid.crs_wkt)
        assert dataset.transform == grid.transform
        assert (dataset.width, dataset.height) == (grid.width, grid.height)
        assert dataset.profile["tiled"] is True
        assert dataset.block_shapes[0] == (512, 512)
        assert dataset.profile["compress"].lower() == "deflate"
        assert dataset.overviews(1)
    assert stats.valid_px_frac == 6 / (grid.width * grid.height)
    assert stats.tiles_included == ("tile_with_underscores",)
    assert stats.dates_used == (DATE_ONE, DATE_TWO)
    assert verify_composite(destination, grid)
    assert not destination.with_suffix(".tif.tmp").exists()


def test_reliability_masks_disqualified_pixels(tmp_path, grid):
    _write_evi_with_reliability(
        tmp_path,
        grid,
        "quality-tile",
        DATE_ONE,
        [[100, 200, 300]],
        [[0, 2, 3]],
        row=4,
        col=6,
    )
    destination = tmp_path / "quality.tif"

    stats = build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        output = dataset.read(1)
    assert output[4, 6:9].tolist() == [100, grid.nodata, grid.nodata]
    assert stats.valid_px_frac == 1 / (grid.width * grid.height)


def test_evi_without_reliability_is_composited_unmasked(tmp_path, grid, caplog):
    _write_tile(
        tmp_path,
        grid,
        "unmasked-tile",
        "EVI",
        DATE_ONE,
        np.array([[150, 250, 350]], dtype=np.int16),
        row=2,
        col=3,
        nodata=grid.nodata,
    )
    destination = tmp_path / "unmasked.tif"
    caplog.set_level(logging.INFO, logger="agro_predictor")

    stats = build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        assert dataset.read(1)[2, 3:6].tolist() == [150, 250, 350]
    assert "compositing EVI unmasked" in caplog.text
    assert stats.tiles_included == ("unmasked-tile",)


def test_overlapping_tiles_use_max_and_leave_uncovered_pixels_nodata(tmp_path, grid):
    _write_evi_with_reliability(
        tmp_path,
        grid,
        "tile-a",
        DATE_ONE,
        np.full((3, 3), 100, dtype=np.int16),
        np.zeros((3, 3), dtype=np.int16),
        row=10,
        col=10,
    )
    _write_evi_with_reliability(
        tmp_path,
        grid,
        "tile-b",
        DATE_ONE,
        np.full((3, 3), 500, dtype=np.int16),
        np.zeros((3, 3), dtype=np.int16),
        row=11,
        col=11,
    )
    destination = tmp_path / "overlap.tif"

    stats = build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        output = dataset.read(1)
    assert output[10, 10] == 100
    assert np.all(output[11:13, 11:13] == 500)
    assert output[13, 13] == 500
    assert output[99, 119] == grid.nodata
    assert stats.valid_px_frac == 14 / (grid.width * grid.height)
    assert stats.tiles_included == ("tile-a", "tile-b")


def test_verify_composite_rejects_corrupt_and_wrong_grid_files(tmp_path, grid):
    _write_evi_with_reliability(
        tmp_path,
        grid,
        "tile-a",
        DATE_ONE,
        [[100]],
        [[0]],
    )
    good = tmp_path / "good.tif"
    build_month_composite(MONTH, grid, tmp_path, good)

    corrupt = tmp_path / "corrupt.tif"
    shutil.copyfile(good, corrupt)
    corrupt.write_bytes(corrupt.read_bytes()[:64])
    wrong_grid = tmp_path / "wrong-grid.tif"
    with rasterio.open(
        wrong_grid,
        "w",
        driver="GTiff",
        width=grid.width - 1,
        height=grid.height,
        count=1,
        dtype="int16",
        crs=CRS.from_wkt(grid.crs_wkt),
        transform=grid.transform * Affine.translation(1, 0),
        nodata=grid.nodata,
    ) as dataset:
        dataset.write(np.full((grid.height, grid.width - 1), grid.nodata, dtype=np.int16), 1)

    assert verify_composite(good, grid)
    assert not verify_composite(corrupt, grid)
    assert not verify_composite(wrong_grid, grid)


def test_nonoverlapping_tile_is_excluded_from_stats(tmp_path, grid, caplog):
    _write_evi_with_reliability(
        tmp_path,
        grid,
        "outside-tile",
        DATE_ONE,
        [[900]],
        [[0]],
        col=500,
    )
    destination = tmp_path / "outside.tif"
    caplog.set_level(logging.INFO, logger="agro_predictor")

    stats = build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        assert np.all(dataset.read(1) == grid.nodata)
    assert "does not overlap the national grid" in caplog.text
    assert stats.valid_px_frac == 0.0
    assert stats.tiles_included == ()
    assert stats.dates_used == ()


def test_epsg4326_tile_reprojects_into_expected_grid_cells(tmp_path, grid):
    size = 40
    geographic_transform = from_bounds(-54.03, -12.03, -53.97, -11.97, size, size)
    evi = np.full((size, size), 777, dtype=np.int16)
    reliability = np.zeros((size, size), dtype=np.int16)
    _write_tile(
        tmp_path,
        grid,
        "geographic-tile",
        "EVI",
        DATE_ONE,
        evi,
        crs=CRS.from_epsg(4326),
        transform=geographic_transform,
        nodata=grid.nodata,
    )
    _write_tile(
        tmp_path,
        grid,
        "geographic-tile",
        "pixel_reliability",
        DATE_ONE,
        reliability,
        crs=CRS.from_epsg(4326),
        transform=geographic_transform,
    )
    destination = tmp_path / "reprojected.tif"

    build_month_composite(MONTH, grid, tmp_path, destination)

    with rasterio.open(destination) as dataset:
        output = dataset.read(1)
    assert np.all(output[57:63, 57:63] == 777)
    assert output[0, 0] == grid.nodata
