"""Persistent national raster grid and state masks for timelapse products."""

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.crs import CRS
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely.geometry import LineString
from shapely.geometry.base import BaseGeometry

from agro_predictor import config, roi

GRID_ID = "brazil_albers_250m_v1"
BRAZIL_ALBERS_PROJ4 = (
    "+proj=aea +lat_1=-2 +lat_2=-22 +lat_0=-12 +lon_0=-54 +ellps=GRS80 +units=m +no_defs"
)
PIXEL_SIZE = 250.0
NATIONAL_PADDING_METERS = 5_000.0
STATE_PADDING_METERS = 2_500.0


@dataclass(frozen=True)
class GridSpec:
    grid_id: str
    crs_wkt: str
    transform: Affine
    width: int
    height: int
    nodata: int = -3000


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _save_array_atomic(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            np.save(temporary, array, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _grid_path() -> Path:
    return config.TIMELAPSE_ROOT / "grid.json"


def build_grid() -> GridSpec:
    """Build the fixed 250 m Brazil Albers grid from all state boundaries."""
    geometries: list[BaseGeometry] = []
    for uf in config.ALL_UFS:
        boundary = roi.load_roi(roi.boundary_path(uf))
        geometries.extend(boundary.geometry)

    crs = CRS.from_proj4(BRAZIL_ALBERS_PROJ4)
    brazil = gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326").to_crs(crs)
    left, bottom, right, top = brazil.total_bounds
    left -= NATIONAL_PADDING_METERS
    bottom -= NATIONAL_PADDING_METERS
    right += NATIONAL_PADDING_METERS
    top += NATIONAL_PADDING_METERS

    x0 = math.floor(left / PIXEL_SIZE) * PIXEL_SIZE
    y0 = math.ceil(top / PIXEL_SIZE) * PIXEL_SIZE
    width = math.ceil((right - x0) / PIXEL_SIZE)
    height = math.ceil((y0 - bottom) / PIXEL_SIZE)
    return GridSpec(
        grid_id=GRID_ID,
        crs_wkt=crs.to_wkt(),
        transform=Affine(PIXEL_SIZE, 0.0, x0, 0.0, -PIXEL_SIZE, y0),
        width=width,
        height=height,
    )


def load_grid() -> GridSpec:
    """Load the persisted national grid, creating it on first use."""
    path = _grid_path()
    if not path.exists():
        grid = build_grid()
        _write_json_atomic(
            path,
            {
                "grid_id": grid.grid_id,
                "crs_wkt": grid.crs_wkt,
                "transform": [
                    grid.transform.a,
                    grid.transform.b,
                    grid.transform.c,
                    grid.transform.d,
                    grid.transform.e,
                    grid.transform.f,
                ],
                "width": grid.width,
                "height": grid.height,
                "nodata": grid.nodata,
            },
        )
        return grid

    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    if payload.get("grid_id") != GRID_ID:
        raise ValueError(
            f"Grid ID mismatch in {path}: expected {GRID_ID!r}, found {payload.get('grid_id')!r}"
        )
    return GridSpec(
        grid_id=payload["grid_id"],
        crs_wkt=payload["crs_wkt"],
        transform=Affine(*payload["transform"]),
        width=int(payload["width"]),
        height=int(payload["height"]),
        nodata=int(payload["nodata"]),
    )


def _uppercase_uf(uf: str) -> str:
    normalized = uf.upper()
    if normalized not in config.ALL_UFS:
        raise ValueError(f"Unknown UF code {uf!r}")
    return normalized


def _windows_path(grid: GridSpec) -> Path:
    return config.TIMELAPSE_ROOT / "masks-cache" / f"{grid.grid_id}_windows.json"


def state_window(grid: GridSpec, uf: str) -> Window:
    """Return a padded, grid-aligned window containing one state."""
    uf = _uppercase_uf(uf)
    cache_path = _windows_path(grid)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as source:
            cached_windows = json.load(source)
    else:
        cached_windows = {}

    if uf in cached_windows:
        return Window(**cached_windows[uf])

    boundary = roi.load_roi(roi.boundary_path(uf)).to_crs(grid.crs_wkt)
    left, bottom, right, top = boundary.total_bounds
    left -= STATE_PADDING_METERS
    bottom -= STATE_PADDING_METERS
    right += STATE_PADDING_METERS
    top += STATE_PADDING_METERS

    col_start = max(0, math.floor((left - grid.transform.c) / grid.transform.a))
    col_stop = min(grid.width, math.ceil((right - grid.transform.c) / grid.transform.a))
    row_start = max(0, math.floor((grid.transform.f - top) / -grid.transform.e))
    row_stop = min(grid.height, math.ceil((grid.transform.f - bottom) / -grid.transform.e))
    window = Window(
        col_off=col_start,
        row_off=row_start,
        width=col_stop - col_start,
        height=row_stop - row_start,
    )
    cached_windows[uf] = {
        "col_off": col_start,
        "row_off": row_start,
        "width": col_stop - col_start,
        "height": row_stop - row_start,
    }
    _write_json_atomic(cache_path, cached_windows)
    return window


def state_mask(grid: GridSpec, uf: str) -> np.ndarray:
    """Return a boolean polygon mask over one state's cached window."""
    uf = _uppercase_uf(uf)
    window = state_window(grid, uf)
    cache_path = config.TIMELAPSE_ROOT / "masks-cache" / f"{grid.grid_id}_{uf}.npy"
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)

    boundary = roi.load_roi(roi.boundary_path(uf)).to_crs(grid.crs_wkt)
    geometries = [geometry.__geo_interface__ for geometry in boundary.geometry]
    mask = geometry_mask(
        geometries,
        out_shape=(int(window.height), int(window.width)),
        transform=window_transform(window, grid.transform),
        invert=True,
    )
    _save_array_atomic(cache_path, mask)
    return mask


def _boundary_lines(geometry) -> list[LineString]:
    if geometry.geom_type == "Polygon":
        return [LineString(ring.coords) for ring in (geometry.exterior, *geometry.interiors)]
    if geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        return [line for part in geometry.geoms for line in _boundary_lines(part)]
    return []


def boundary_overlay(grid: GridSpec, decimation: int) -> np.ndarray:
    """Rasterize state polygon rings into a cached decimated alpha overlay."""
    if not isinstance(decimation, int) or decimation <= 0:
        raise ValueError("decimation must be a positive integer")

    cache_path = config.TIMELAPSE_ROOT / "masks-cache" / f"{grid.grid_id}_boundary_{decimation}.npy"
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)

    lines = []
    for uf in config.ALL_UFS:
        boundary = roi.load_roi(roi.boundary_path(uf)).to_crs(grid.crs_wkt)
        for geometry in boundary.geometry:
            lines.extend(_boundary_lines(geometry))

    out_shape = (
        math.ceil(grid.height / decimation),
        math.ceil(grid.width / decimation),
    )
    overlay = rasterize(
        ((line, 255) for line in lines),
        out_shape=out_shape,
        transform=grid.transform * Affine.scale(decimation),
        fill=0,
        dtype=np.uint8,
    )
    _save_array_atomic(cache_path, overlay)
    return overlay


def national_mask(grid: GridSpec, decimation: int) -> np.ndarray:
    """Rasterize all state polygons into a cached decimated national land mask."""
    if not isinstance(decimation, int) or decimation <= 0:
        raise ValueError("decimation must be a positive integer")

    cache_path = (
        config.TIMELAPSE_ROOT / "masks-cache" / f"{grid.grid_id}_national_mask_{decimation}.npy"
    )
    if cache_path.exists():
        return np.load(cache_path, allow_pickle=False)

    geometries: list[dict[str, object]] = []
    for uf in config.ALL_UFS:
        boundary = roi.load_roi(roi.boundary_path(uf)).to_crs(grid.crs_wkt)
        geometries.extend(geometry.__geo_interface__ for geometry in boundary.geometry)

    out_shape = (
        math.ceil(grid.height / decimation),
        math.ceil(grid.width / decimation),
    )
    mask = rasterize(
        ((geometry, 1) for geometry in geometries),
        out_shape=out_shape,
        transform=grid.transform * Affine.scale(decimation),
        fill=0,
        dtype=np.uint8,
    ).astype(bool)
    _save_array_atomic(cache_path, mask)
    return mask
