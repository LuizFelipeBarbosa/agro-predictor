"""Brazil Data Cube Sentinel-2 temporal imagery provider."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import cast

import httpx
import pystac
import rio_tiler.io
from rio_tiler.errors import RioTilerError

from agro_predictor import config
from agro_predictor.labeler.imagery.base import (
    ImageryDate,
    ImageryNotFoundError,
    ImageryResult,
)

log = logging.getLogger(__name__)

COLLECTION = "S2-16D-2"

_TRUE_COLOR_ASSETS = ("B04", "B03", "B02")
_CACHE_DIRECTORY = Path("data") / "labeler" / "imagery_cache"


def _cache_directory() -> Path:
    directory = config.PROJECT_ROOT / _CACHE_DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _date_cache_path(lon: float, lat: float, start: str, end: str) -> Path:
    key = f"{COLLECTION}|{round(lon, 3)}|{round(lat, 3)}|{start}|{end}"
    return _cache_directory() / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def _item_cache_path(item_id: str) -> Path:
    digest = hashlib.sha256(f"{COLLECTION}|item|{item_id}".encode()).hexdigest()
    return _cache_directory() / f"item-{digest}.json"


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")


def _decode_cached_dates(value: object) -> tuple[ImageryDate, ...]:
    if not isinstance(value, list):
        raise TypeError("cached imagery dates must be a list")
    dates = []
    for entry in value:
        if not isinstance(entry, dict):
            raise TypeError("cached imagery date must be an object")
        item_id = entry["item_id"]
        date = entry["date"]
        cloud_cover = entry["cloud_cover"]
        if not isinstance(item_id, str) or not isinstance(date, str):
            raise TypeError("cached imagery date has invalid fields")
        if cloud_cover is not None:
            cloud_cover = float(cloud_cover)
        dates.append(ImageryDate(item_id=item_id, date=date, cloud_cover=cloud_cover))
    return tuple(dates)


def _date_from_item(item: object) -> ImageryDate:
    if not isinstance(item, dict):
        raise TypeError("STAC feature is not an object")
    item_id = item["id"]
    properties = item["properties"]
    if not isinstance(item_id, str) or not isinstance(properties, dict):
        raise TypeError("STAC feature has invalid fields")

    timestamp = properties.get("datetime") or properties.get("start_datetime")
    if not isinstance(timestamp, str) or len(timestamp) < 10:
        raise ValueError("STAC feature is missing its date")

    cloud_cover_value = properties.get("eo:cloud_cover")
    cloud_cover = None if cloud_cover_value is None else float(cloud_cover_value)
    if cloud_cover is not None and not math.isfinite(cloud_cover):
        raise ValueError("STAC feature has invalid cloud cover")
    return ImageryDate(item_id=item_id, date=timestamp[:10], cloud_cover=cloud_cover)


def _deduplicate_dates(items: list[ImageryDate]) -> tuple[ImageryDate, ...]:
    by_date: dict[str, ImageryDate] = {}
    for item in items:
        current = by_date.get(item.date)
        item_rank = math.inf if item.cloud_cover is None else item.cloud_cover
        current_rank = (
            math.inf if current is None or current.cloud_cover is None else current.cloud_cover
        )
        if current is None or item_rank < current_rank:
            by_date[item.date] = item
    return tuple(by_date[date] for date in sorted(by_date))


def _warning(error: Exception) -> str:
    if isinstance(error, httpx.TimeoutException):
        return "imagery request timed out"
    if isinstance(error, httpx.HTTPStatusError):
        return f"imagery service returned HTTP {error.response.status_code}"
    return "imagery dates are temporarily unavailable"


class BDCSentinelProvider:
    """Serve BDC 16-day Sentinel-2 composites and their acquisition dates."""

    name = "bdc-s2"

    def dates(self, lon: float, lat: float, start: str, end: str) -> ImageryResult:
        cache_path = _date_cache_path(lon, lat, start, end)
        if cache_path.is_file():
            try:
                return ImageryResult(_decode_cached_dates(_read_json(cache_path)), warning=None)
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                pass

        try:
            response = httpx.post(
                f"{config.BDC_STAC_URL}/search",
                json={
                    "collections": [COLLECTION],
                    "intersects": {"type": "Point", "coordinates": [lon, lat]},
                    "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
                    "limit": 100,
                },
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload["features"], list):
                raise TypeError("STAC response is missing features")
            dates = _deduplicate_dates([_date_from_item(item) for item in payload["features"]])
            _write_json(
                cache_path,
                [
                    {
                        "item_id": item.item_id,
                        "date": item.date,
                        "cloud_cover": item.cloud_cover,
                    }
                    for item in dates
                ],
            )
            return ImageryResult(dates=dates, warning=None)
        except Exception as error:  # noqa: BLE001 - provider failures must never reach callers
            log.warning(f"imagery provider request failed: {error}")
            return ImageryResult(dates=(), warning=_warning(error))

    def _item(self, item_id: str) -> dict:
        cache_path = _item_cache_path(item_id)
        if cache_path.is_file():
            try:
                cached = _read_json(cache_path)
                if isinstance(cached, dict):
                    return cached
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        try:
            response = httpx.get(
                f"{config.BDC_STAC_URL}/collections/{COLLECTION}/items/{item_id}",
                timeout=10,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ImageryNotFoundError("Imagery item could not be resolved") from error

        payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("STAC item response is not an object")
        _write_json(cache_path, payload)
        return payload

    def tile(self, item_id: str, z: int, x: int, y: int) -> bytes:
        item_dict = self._item(item_id)
        missing_assets = [
            name for name in _TRUE_COLOR_ASSETS if name not in item_dict.get("assets", {})
        ]
        if missing_assets:
            raise ImageryNotFoundError("Imagery item has no true-color assets")

        try:
            item = pystac.Item.from_dict(item_dict)
            with rio_tiler.io.STACReader(
                None,
                item=item,
                include_assets=set(_TRUE_COLOR_ASSETS),
            ) as source:
                image = source.tile(x, y, z, assets=_TRUE_COLOR_ASSETS, asset_as_band=True)
            return image.post_process(in_range=((0, 3000),) * 3).render(img_format="PNG")
        except RioTilerError as error:
            raise ImageryNotFoundError("Imagery tile could not be resolved") from error

    def item_bounds(self, item_id: str) -> tuple[float, float, float, float] | None:
        try:
            bbox = self._item(item_id)["bbox"]
            if not isinstance(bbox, list) or len(bbox) < 4:
                return None
            return cast(
                tuple[float, float, float, float], tuple(float(value) for value in bbox[:4])
            )
        except (ImageryNotFoundError, KeyError, OSError, TypeError, ValueError):
            return None
