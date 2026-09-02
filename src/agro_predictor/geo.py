"""Shared geospatial helpers."""

from os import PathLike

import numpy as np
import rasterio

MODIS_PIXEL_SIZE_M: float = 231.65635826395825


def pixel_area_km2(transform: rasterio.Affine) -> float:
    """Return one raster pixel's area in square kilometres."""
    return abs(transform.a * transform.e) / 1e6


def grid_cells(
    lons: np.ndarray,
    lats: np.ndarray,
    cell_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return floor-based grid cell columns and rows for point coordinates."""
    cols = np.floor(np.asarray(lons, dtype=float) / cell_deg).astype(np.int64)
    rows = np.floor(np.asarray(lats, dtype=float) / cell_deg).astype(np.int64)
    return cols, rows


def sample_raster_codes(
    path: str | PathLike[str],
    lons: np.ndarray,
    lats: np.ndarray,
    *,
    nodata: int | None = None,
) -> np.ndarray:
    """Sample raster codes at points, returning -1 for nodata or out-of-bounds points."""
    longitude_values = np.asarray(lons, dtype=float)
    latitude_values = np.asarray(lats, dtype=float)

    with rasterio.open(path) as src:
        band = src.read(1)
        row_indices, col_indices = rasterio.transform.rowcol(
            src.transform,
            longitude_values,
            latitude_values,
        )
        row_indices = np.asarray(row_indices)
        col_indices = np.asarray(col_indices)
        valid = (
            (row_indices >= 0)
            & (row_indices < src.height)
            & (col_indices >= 0)
            & (col_indices < src.width)
        )
        result = np.full(longitude_values.shape, -1, dtype=np.int64)
        sampled = band[row_indices[valid], col_indices[valid]]
        effective_nodata = nodata if nodata is not None else src.nodata
        if effective_nodata is not None:
            sampled_valid = sampled != effective_nodata
            valid_positions = np.flatnonzero(valid)
            result.flat[valid_positions[sampled_valid]] = sampled[sampled_valid]
        else:
            result[valid] = sampled

    return result
