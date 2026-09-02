"""Build fixed-grid monthly maximum-EVI composites."""

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import array_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds

from agro_predictor.timelapse import months
from agro_predictor.timelapse.grid import GridSpec

log = logging.getLogger(__name__)

RELIABILITY_KEEP = frozenset({0, 1})
# To test a stricter quality threshold, change the constant above to frozenset({0}).


@dataclass(frozen=True)
class CompositeStats:
    month: str
    valid_px_frac: float
    tiles_included: tuple[str, ...]
    dates_used: tuple[str, ...]


def _discover_inputs(month: str, cache_dir: Path) -> list[tuple[str, str, Path, Path | None]]:
    inputs: list[tuple[str, str, Path, Path | None]] = []
    prefix = "TERRA_MODIS_"
    for composite_date in months.composite_dates_for_month(month):
        date = composite_date.isoformat()
        suffix = f"_EVI_{date}.tif"
        for evi_path in sorted(cache_dir.glob(f"{prefix}*_EVI_{date}.tif")):
            tile = evi_path.name[len(prefix) : -len(suffix)]
            reliability_path: Path | None
            reliability_path = cache_dir / (f"{prefix}{tile}_pixel_reliability_{date}.tif")
            if not reliability_path.exists():
                log.warning(
                    f"warning: no pixel_reliability for tile {tile} date {date}; "
                    "compositing EVI unmasked"
                )
                reliability_path = None
            inputs.append((date, tile, evi_path, reliability_path))
    return inputs


def _reproject_tile(
    *,
    date: str,
    tile: str,
    evi_path: Path,
    reliability_path: Path | None,
    grid: GridSpec,
    dst_crs: CRS,
) -> tuple[int, int, int, int, np.ndarray] | None:
    with rasterio.open(evi_path) as source:
        evi = source.read(1)
        source_nodata = source.nodata if source.nodata is not None else grid.nodata
        evi[evi == source_nodata] = grid.nodata

        if reliability_path is not None:
            with rasterio.open(reliability_path) as reliability_source:
                reliability = reliability_source.read(1)
            evi[~np.isin(reliability, tuple(RELIABILITY_KEEP))] = grid.nodata

        left, bottom, right, top = transform_bounds(
            source.crs,
            dst_crs,
            *source.bounds,
        )
        grid_left, grid_bottom, grid_right, grid_top = array_bounds(
            grid.height,
            grid.width,
            grid.transform,
        )
        clipped_left = max(left, grid_left)
        clipped_bottom = max(bottom, grid_bottom)
        clipped_right = min(right, grid_right)
        clipped_top = min(top, grid_top)
        if clipped_left >= clipped_right or clipped_bottom >= clipped_top:
            log.warning(f"warning: tile {tile} date {date} does not overlap the national grid")
            return None

        window = from_bounds(
            clipped_left,
            clipped_bottom,
            clipped_right,
            clipped_top,
            transform=grid.transform,
        )
        col_start = max(0, math.floor(window.col_off))
        row_start = max(0, math.floor(window.row_off))
        col_stop = min(grid.width, math.ceil(window.col_off + window.width))
        row_stop = min(grid.height, math.ceil(window.row_off + window.height))
        if col_start >= col_stop or row_start >= row_stop:
            log.warning(f"warning: tile {tile} date {date} has an empty national-grid window")
            return None

        destination = np.full(
            (row_stop - row_start, col_stop - col_start),
            grid.nodata,
            dtype=np.int16,
        )
        window_transform = grid.transform * Affine.translation(col_start, row_start)
        reproject(
            source=evi,
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=window_transform,
            dst_crs=dst_crs,
            src_nodata=grid.nodata,
            dst_nodata=grid.nodata,
            resampling=Resampling.nearest,
        )
    return row_start, row_stop, col_start, col_stop, destination


def build_month_composite(
    month: str,
    grid: GridSpec,
    cache_dir: Path,
    dest: Path,
) -> CompositeStats:
    """Build one monthly maximum-EVI composite on the fixed national grid."""
    cache_dir = Path(cache_dir)
    inputs = _discover_inputs(month, cache_dir)
    national = np.full((grid.height, grid.width), grid.nodata, dtype=np.int16)
    dst_crs = CRS.from_wkt(grid.crs_wkt)
    tiles_included = set()
    dates_used = set()

    for date, tile, evi_path, reliability_path in inputs:
        projected = _reproject_tile(
            date=date,
            tile=tile,
            evi_path=evi_path,
            reliability_path=reliability_path,
            grid=grid,
            dst_crs=dst_crs,
        )
        if projected is None:
            continue
        row_start, row_stop, col_start, col_stop, tile_data = projected
        national_window = national[row_start:row_stop, col_start:col_stop]
        # Valid EVI is [-2000, 10000], entirely above nodata (-3000), so maximum
        # selects the best observation and leaves nodata only when all inputs are nodata.
        national_window[:] = np.maximum(national_window, tile_data)
        tiles_included.add(tile)
        dates_used.add(date)
        del projected, tile_data

    valid_px_frac = float(np.count_nonzero(national != grid.nodata)) / (grid.width * grid.height)

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with rasterio.open(
            temporary_path,
            "w",
            driver="GTiff",
            dtype="int16",
            count=1,
            width=grid.width,
            height=grid.height,
            crs=dst_crs,
            transform=grid.transform,
            nodata=grid.nodata,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="deflate",
            BIGTIFF="IF_SAFER",
        ) as dataset:
            dataset.write(national, 1)
        with rasterio.open(temporary_path, "r+") as dataset:
            dataset.build_overviews([2, 4, 8, 16, 32], Resampling.average)
            dataset.update_tags(ns="rio_overview", resampling="average")
        os.replace(temporary_path, dest)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return CompositeStats(
        month=month,
        valid_px_frac=valid_px_frac,
        tiles_included=tuple(sorted(tiles_included)),
        dates_used=tuple(sorted(dates_used)),
    )


def verify_composite(path: Path, grid: GridSpec) -> bool:
    """Return whether a composite is readable and matches the fixed grid."""
    try:
        with rasterio.open(path) as dataset:
            if dataset.crs != CRS.from_wkt(grid.crs_wkt):
                return False
            if dataset.transform != grid.transform:
                return False
            if dataset.width != grid.width or dataset.height != grid.height:
                return False
            if dataset.nodata != grid.nodata:
                return False
            dataset.read(
                1,
                out_shape=(1, min(512, dataset.height), min(512, dataset.width)),
            )
    except Exception:  # noqa: BLE001 -- any raster or filesystem error means invalid output
        return False
    return True
