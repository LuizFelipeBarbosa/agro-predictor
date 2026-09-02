"""Run-scoped raster tile rendering and point-probe API routes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Response
from rasterio.errors import RasterioError
from rio_tiler.errors import RioTilerError
from rio_tiler.io import Reader
from rio_tiler.models import ImageData, PointData
from rio_tiler.mosaic import mosaic_reader

from agro_predictor import runs
from agro_predictor.labeler.runs_api import resolve_run
from agro_predictor.labeler.schemas import PointResponse

router = APIRouter()

_CACHE_HEADERS = {"Cache-Control": "public, max-age=3600"}
_CONFIDENCE_COLORMAP = {
    index: (
        index,
        min(255, index * 3 // 2),
        160 - index // 2 if index < 160 else index - 160,
        255,
    )
    for index in range(256)
}


def _hex_rgba(color: str) -> tuple[int, int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16), 255


def _tile_reader(path: str, x: int, y: int, z: int, **options) -> ImageData:
    with Reader(path) as source:
        return source.tile(x, y, z, **options)


def _read_tile(
    paths: Sequence[Path],
    x: int,
    y: int,
    z: int,
    *,
    resampling_method: str,
) -> ImageData:
    if not paths:
        raise HTTPException(status_code=404, detail="Raster layer not found")
    try:
        if len(paths) == 1:
            with Reader(str(paths[0])) as source:
                return source.tile(x, y, z, resampling_method=resampling_method)
        image, _ = mosaic_reader(
            [str(path) for path in paths],
            _tile_reader,
            x,
            y,
            z,
            resampling_method=resampling_method,
            threads=1,
        )
        return image
    except (RioTilerError, RasterioError, OSError) as error:
        raise HTTPException(status_code=404, detail="Tile is outside raster coverage") from error


def _point_in_source(
    sources: Sequence[tuple[Path, str | None]],
    longitude: float,
    latitude: float,
) -> tuple[str | None, PointData]:
    """Return the first non-nodata raster point and its optional manifest tile id."""
    for path, tile_id in sources:
        try:
            with Reader(str(path)) as source:
                point = source.point(longitude, latitude)
        except (RioTilerError, RasterioError, OSError):
            continue
        if not np.ma.getmaskarray(point.array).any():
            return tile_id, point
    raise HTTPException(status_code=404, detail="Point is outside raster coverage")


@router.get("/runs/{run}/tiles/class/{z}/{x}/{y}.png")
def class_tile(
    z: int,
    x: int,
    y: int,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
    classes: str | None = None,
) -> Response:
    """Render a nearest-neighbor categorical PNG tile using the run legend."""
    paths = (
        (manifest.mosaic,)
        if manifest.mosaic is not None
        else tuple(result.path for result in manifest.rasters.get("class", ()))
    )
    image = _read_tile(paths, x, y, z, resampling_method="nearest")
    colormap = {0: (0, 0, 0, 0)}
    requested_names = tuple(name.strip() for name in (classes or "").split(",") if name.strip())
    if requested_names:
        valid_names = tuple(entry.name for entry in manifest.legend)
        unknown_names = sorted(set(requested_names) - set(valid_names))
        if unknown_names:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Unknown class names: {', '.join(unknown_names)}. "
                    f"Valid names: {', '.join(valid_names)}"
                ),
            )
        visible_names = set(requested_names)
        colormap.update(
            {
                entry.code: (
                    _hex_rgba(entry.color) if entry.name in visible_names else (0, 0, 0, 0)
                )
                for entry in manifest.legend
            }
        )
    else:
        colormap.update({entry.code: _hex_rgba(entry.color) for entry in manifest.legend})
    return Response(
        content=image.render(img_format="PNG", colormap=colormap),
        media_type="image/png",
        headers=_CACHE_HEADERS,
    )


@router.get("/runs/{run}/tiles/confidence/{z}/{x}/{y}.png")
def confidence_tile(
    z: int,
    x: int,
    y: int,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
) -> Response:
    """Render maximum model probability as a fixed blue-to-yellow PNG tile."""
    probability_results = manifest.rasters.get("bayes") or manifest.rasters.get("probs", ())
    image = _read_tile(
        tuple(result.path for result in probability_results),
        x,
        y,
        z,
        resampling_method="bilinear",
    )
    invalid = np.ma.getmaskarray(image.array).any(axis=0)
    confidence = np.clip(image.array.data.max(axis=0) / 10000.0, 0.0, 1.0)
    color_indexes = np.rint(confidence * 255).astype(np.uint8)
    rendered = ImageData(
        np.ma.MaskedArray(color_indexes[np.newaxis, ...], mask=invalid[np.newaxis, ...])
    )
    return Response(
        content=rendered.render(img_format="PNG", colormap=_CONFIDENCE_COLORMAP),
        media_type="image/png",
        headers=_CACHE_HEADERS,
    )


@router.get("/runs/{run}/point", response_model=PointResponse)
def point_probe(
    response: Response,
    manifest: Annotated[runs.RunManifest, Depends(resolve_run)],
    lon: float,
    lat: float,
) -> PointResponse:
    """Read the categorical class and normalized probabilities at a WGS84 point."""
    class_sources: tuple[tuple[Path, str | None], ...]
    if manifest.mosaic is not None:
        class_sources = ((manifest.mosaic, None),)
    else:
        class_sources = tuple(
            (result.path, result.tile) for result in manifest.rasters.get("class", ())
        )
    source_tile, class_point = _point_in_source(class_sources, lon, lat)

    class_code = int(class_point.data[0])
    names_by_code = {entry.code: entry.name for entry in manifest.legend}
    predicted_label = names_by_code.get(class_code)
    if predicted_label is None or class_code == 0:
        raise HTTPException(status_code=404, detail="Point lands on nodata")

    probability_results = manifest.rasters.get("bayes") or manifest.rasters.get("probs", ())
    if source_tile is not None:
        matching_results = tuple(
            result for result in probability_results if result.tile == source_tile
        )
        if matching_results:
            probability_results = matching_results
    probability_sources = tuple((result.path, result.tile) for result in probability_results)
    _, probability_point = _point_in_source(probability_sources, lon, lat)
    values = probability_point.data.astype(float)
    if len(values) != len(manifest.legend) or not np.isfinite(values).all():
        raise HTTPException(status_code=404, detail="Point lands on nodata")
    total = float(values.sum())
    if total <= 0:
        raise HTTPException(status_code=404, detail="Point lands on nodata")
    normalized = values / total

    response.headers.update(_CACHE_HEADERS)
    return PointResponse(
        predicted_label=predicted_label,
        class_code=class_code,
        probabilities={
            entry.name: float(normalized[index]) for index, entry in enumerate(manifest.legend)
        },
        confidence=float(normalized.max()),
    )
