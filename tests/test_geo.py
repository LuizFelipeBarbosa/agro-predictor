import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from agro_predictor import geo


def test_modis_pixel_size_has_full_precision():
    assert geo.MODIS_PIXEL_SIZE_M == 231.65635826395825
    assert round(2000.0 / geo.MODIS_PIXEL_SIZE_M) == 9


def test_pixel_area_km2_uses_transform():
    transform = from_origin(0.0, 0.0, 250.0, 400.0)

    assert geo.pixel_area_km2(transform) == pytest.approx(0.1)


def test_grid_cells_floor_negative_coordinates():
    longitudes = np.array([-1.0, -0.999, -0.5, -0.1, 0.0, 0.5])
    latitudes = np.array([-1.001, -1.0, -0.501, -0.5, -0.001, 0.0])

    cols, rows = geo.grid_cells(longitudes, latitudes, 0.5)

    np.testing.assert_array_equal(cols, np.array([-2, -2, -1, -1, 0, 1]))
    np.testing.assert_array_equal(rows, np.array([-3, -2, -2, -1, -1, 0]))


def test_sample_raster_codes_matches_rasterio_and_handles_invalid_points(tmp_path):
    raster_path = tmp_path / "codes.tif"
    transform = from_origin(-4.0, 4.0, 1.0, 1.0)
    data = np.array(
        [
            [1, 2, 3, 4],
            [5, 255, 7, 8],
            [9, 10, 11, 12],
            [13, 14, 15, 16],
        ],
        dtype=np.uint8,
    )
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=transform,
        nodata=255,
    ) as destination:
        destination.write(data, 1)

    inside_points = [(-3.5, 3.5), (-1.5, 1.5), (-0.5, 0.5)]
    nodata_point = (-2.5, 2.5)
    outside_point = (0.5, 2.5)
    with rasterio.open(raster_path) as source:
        expected_inside = np.array(
            [next(source.sample([point]))[0] for point in inside_points],
            dtype=np.int64,
        )

    points = [*inside_points, nodata_point, outside_point]
    actual = geo.sample_raster_codes(
        raster_path,
        np.array([point[0] for point in points]),
        np.array([point[1] for point in points]),
    )

    np.testing.assert_array_equal(actual[: len(inside_points)], expected_inside)
    np.testing.assert_array_equal(actual[len(inside_points) :], np.array([-1, -1]))
