"""Download BDC imagery into the local MOD13Q1 cache."""

import json
import logging
import time
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import cast
from urllib.parse import urlencode

import rasterio

from agro_predictor.config import BDC_STAC_URL, PROJECT_ROOT, RunConfig
from agro_predictor.roi import load_roi

log = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "mod13q1"

STAC_PAGE_SIZE = 50
DOWNLOAD_WORKERS = 4
DOWNLOAD_ATTEMPTS = 6
DOWNLOAD_TIMEOUT_SECONDS = 120
USER_AGENT = "agro-predictor"

SITS_BAND_TO_STAC_ASSET = {
    "NDVI": "NDVI",
    "EVI": "EVI",
    "BLUE": "blue_reflectance",
    "RED": "red_reflectance",
    "NIR": "NIR_reflectance",
    "MIR": "MIR_reflectance",
    "pixel_reliability": "pixel_reliability",
}


def _bbox(config: RunConfig) -> tuple[float, float, float, float]:
    roi = load_roi(config.roi)
    if isinstance(roi, dict):
        return (
            float(roi["lon_min"]),
            float(roi["lat_min"]),
            float(roi["lon_max"]),
            float(roi["lat_max"]),
        )
    return cast(
        tuple[float, float, float, float], tuple(float(value) for value in roi.total_bounds)
    )


def _fetch_stac_page(
    collection: str,
    bbox: tuple[float, ...],
    datetime_range: str,
    page: int,
) -> dict:
    query = urlencode(
        {
            "bbox": ",".join(str(value) for value in bbox),
            "datetime": datetime_range,
            "limit": STAC_PAGE_SIZE,
            "page": page,
        }
    )
    url = f"{BDC_STAC_URL}/collections/{collection.lower()}/items?{query}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        return json.load(response)


def _assets_from_item(item: dict, bands: tuple[str, ...]) -> list[dict]:
    properties = item["properties"]
    tile = properties["bdc:tiles"][0]
    date = properties["datetime"][:10]
    item_assets = item.get("assets", {})
    assets = []
    for band in bands:
        try:
            asset_key = SITS_BAND_TO_STAC_ASSET[band]
        except KeyError as error:
            known = ", ".join(sorted(SITS_BAND_TO_STAC_ASSET))
            raise ValueError(f"Unknown SITS band {band!r}; known bands: {known}") from error
        if asset_key not in item_assets:
            continue
        asset = item_assets[asset_key]
        assets.append(
            {
                "tile": tile,
                "band": band,
                "date": date,
                "href": asset["href"],
                "size": asset.get("bdc:size"),
                "bbox": item.get("bbox"),
            }
        )
    return assets


# ~1 km^2: excludes degenerate tile/ROI slivers while keeping any real border
# strip (even a single-pixel-wide strip along a tile edge is far larger).
MIN_TILE_OVERLAP_DEG2 = 1e-4


def filter_assets_to_roi(assets: list[dict], roi) -> list[dict]:
    """Drop assets of tiles whose footprint has no real overlap with the ROI.

    BDC's sinusoidal tiles get heavily inflated lon/lat bboxes far from the
    grid's central meridian, so the STAC bbox search can return tiles that
    never touch the ROI polygon. Classifying such a tile fails inside terra
    with an "invalid extent" error, and downloading it wastes gigabytes.
    """
    from shapely.geometry import box

    loaded = load_roi(roi)
    if isinstance(loaded, dict):
        geometry = box(loaded["lon_min"], loaded["lat_min"], loaded["lon_max"], loaded["lat_max"])
    else:
        geometry = loaded.geometry.union_all()

    tile_ok: dict[str, bool] = {}
    for asset in assets:
        tile = asset["tile"]
        if tile not in tile_ok:
            bbox = asset.get("bbox")
            tile_ok[tile] = (
                bbox is None or geometry.intersection(box(*bbox)).area >= MIN_TILE_OVERLAP_DEG2
            )
    dropped = sorted(tile for tile, ok in tile_ok.items() if not ok)
    if dropped:
        log.info(f"Skipping tile(s) with no ROI overlap: {', '.join(dropped)}")
    return [asset for asset in assets if tile_ok[asset["tile"]]]


def list_assets(
    collection: str,
    bbox: tuple[float, ...],
    start_date: str,
    end_date: str,
    bands: tuple[str, ...],
) -> list[dict]:
    """List requested band assets intersecting a bounding box and date range."""
    assets = []
    page = 1
    while True:
        features = _fetch_stac_page(
            collection,
            bbox,
            f"{start_date}/{end_date}",
            page,
        ).get("features", [])
        for item in features:
            assets.extend(_assets_from_item(item, bands))
        if len(features) < STAC_PAGE_SIZE:
            break
        page += 1

    matched_bands = {asset["band"] for asset in assets}
    unmatched_bands = sorted(set(bands) - matched_bands)
    if unmatched_bands:
        raise RuntimeError(
            "No STAC assets matched requested band(s): "
            f"{', '.join(unmatched_bands)}. The BDC asset schema may have changed."
        )
    return assets


def list_run_assets(config: RunConfig) -> list[dict]:
    """List the requested band assets intersecting a run's ROI and dates."""
    return list_assets(
        config.collection,
        _bbox(config),
        config.start_date,
        config.end_date,
        config.bands,
    )


def _destination_path(asset: dict, dest_root: Path) -> Path:
    return dest_root / (f"TERRA_MODIS_{asset['tile']}_{asset['band']}_{asset['date']}.tif")


def missing_assets(cfg: RunConfig) -> tuple[list[dict], list[Path]]:
    """ROI-filtered required assets for a run, and the cache paths still missing on disk."""
    assets = filter_assets_to_roi(list_run_assets(cfg), cfg.roi)
    missing = [
        _destination_path(asset, DEFAULT_CACHE_DIR)
        for asset in assets
        if not _destination_path(asset, DEFAULT_CACHE_DIR).exists()
    ]
    return assets, missing


def _is_cached(asset: dict, destination: Path) -> bool:
    if not destination.exists():
        return False
    size = destination.stat().st_size
    expected_size = asset["size"]
    return size == expected_size if expected_size is not None else size > 0


def _download_asset(asset: dict, destination: Path) -> None:
    partial = destination.with_suffix(f"{destination.suffix}.part")
    expected_size = asset["size"]
    last_error = None

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            if partial.exists() and expected_size is not None:
                partial_size = partial.stat().st_size
                if partial_size == expected_size:
                    partial.replace(destination)
                    return
                if partial_size > expected_size:
                    partial.unlink()

            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": USER_AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(asset["href"], headers=headers)
            with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                mode = "ab" if offset and response.status == 206 else "wb"
                with partial.open(mode) as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)

            downloaded_size = partial.stat().st_size
            if expected_size is not None and downloaded_size != expected_size:
                raise OSError(f"expected {expected_size} bytes, received {downloaded_size}")
            if downloaded_size == 0:
                raise OSError("downloaded file is empty")
            partial.replace(destination)
            return
        except Exception as error:  # noqa: BLE001 -- retry transient HTTP and I/O failures
            log.warning(
                f"download attempt {attempt}/{DOWNLOAD_ATTEMPTS} for "
                f"{destination.name} failed: {error}"
            )
            last_error = error
            if attempt < DOWNLOAD_ATTEMPTS:
                time.sleep(attempt)

    raise RuntimeError(
        f"Failed to download {destination.name} after {DOWNLOAD_ATTEMPTS} attempts: {last_error}"
    ) from last_error


def _download_missing_assets(assets: list[dict], dest_root: Path) -> None:
    dest_root.mkdir(parents=True, exist_ok=True)
    pending = []
    completed = 0
    total = len(assets)

    for asset in assets:
        destination = _destination_path(asset, dest_root)
        if _is_cached(asset, destination):
            completed += 1
            log.info(f"{completed}/{total}")
        else:
            pending.append((asset, destination))

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:
        futures = {
            executor.submit(_download_asset, asset, destination): destination
            for asset, destination in pending
        }
        for future in as_completed(futures):
            future.result()
            completed += 1
            log.info(f"{completed}/{total}")

    if total == 0:
        log.info("0/0")


def _is_readable_geotiff(path: Path) -> bool:
    try:
        with rasterio.open(path) as dataset:
            if dataset.count < 1 or dataset.width < 1 or dataset.height < 1:
                return False
            dataset.read(1, window=((0, 1), (0, 1)))
    except Exception:  # noqa: BLE001 -- any raster failure means the cache file is unusable
        log.warning(f"{path} failed the GeoTIFF readability check")
        return False
    return True


def verify_cached_files(paths: Sequence[Path], *, workers: int = DOWNLOAD_WORKERS) -> list[Path]:
    """Return the subset of existing paths that fail the GeoTIFF readability check.

    Verifies each unique path at most once (dedupes repeated paths within a
    single call) and does the checking with a thread pool sized `workers`,
    since `_is_readable_geotiff` is I/O-bound (rasterio/GDAL open + a small
    read) and safely parallelizable across independent files.
    """
    unique_paths = list(dict.fromkeys(path for path in paths if path.exists()))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        readability = executor.map(_is_readable_geotiff, unique_paths)
        return [
            path
            for path, is_readable in zip(unique_paths, readability, strict=True)
            if not is_readable
        ]


def _remove_corrupt_files(assets: list[dict], dest_root: Path) -> list[dict]:
    destinations = [_destination_path(asset, dest_root) for asset in assets]
    existing = [destination for destination in destinations if destination.exists()]
    unreadable = set(verify_cached_files(existing))

    corrupt = []
    for asset, destination in zip(assets, destinations, strict=True):
        if destination.exists() and destination not in unreadable:
            continue
        if destination.exists():
            destination.unlink()
            log.warning(f"Invalid GeoTIFF removed: {destination}")
        corrupt.append(asset)
    return corrupt


def prefetch_run(
    config: RunConfig,
    dest_root: Path = DEFAULT_CACHE_DIR,
) -> Path:
    """Download and verify every COG needed by a run."""
    dest_root = Path(dest_root)
    assets = filter_assets_to_roi(list_run_assets(config), config.roi)
    _download_missing_assets(assets, dest_root)

    corrupt = _remove_corrupt_files(assets, dest_root)
    if corrupt:
        log.info(f"Retrying {len(corrupt)} invalid GeoTIFF(s)")
        _download_missing_assets(corrupt, dest_root)

    still_corrupt = _remove_corrupt_files(corrupt, dest_root)
    if still_corrupt:
        names = ", ".join(_destination_path(asset, dest_root).name for asset in still_corrupt)
        raise RuntimeError(f"GeoTIFF integrity check failed after retry: {names}")
    return dest_root
