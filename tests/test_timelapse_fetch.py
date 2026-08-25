import numpy as np
import pytest
import rasterio

from agro_predictor import config, prefetch
from agro_predictor.timelapse import fetch


def _asset(tile, band, date):
    return {
        "tile": tile,
        "band": band,
        "date": date,
        "href": f"https://example.test/{tile}/{band}/{date}.tif",
        "size": None,
        "bbox": [-60.0, -20.0, -59.0, -19.0],
    }


def _write_readable_geotiff(path):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=1,
        height=1,
        count=1,
        dtype="int16",
        transform=rasterio.transform.from_origin(0, 1, 1, 1),
    ) as dataset:
        dataset.write(np.array([[100]], dtype=np.int16), 1)


def test_list_month_assets_drops_dates_outside_the_month_schedule(monkeypatch):
    listed = [
        _asset("tile-a", "EVI", "2025-01-01"),
        _asset("tile-a", "EVI", "2025-01-17"),
        _asset("tile-a", "EVI", "2025-02-02"),
    ]
    calls = []

    def fake_list_assets(collection, bbox, start_date, end_date, bands):
        calls.append((collection, bbox, start_date, end_date, bands))
        return listed

    monkeypatch.setattr(prefetch, "list_assets", fake_list_assets)

    assets = fetch.list_month_assets("2025-01")

    assert [asset["date"] for asset in assets] == ["2025-01-01", "2025-01-17"]
    assert calls == [
        (
            "mod13q1-6.1",
            (
                config.BRAZIL_BBOX["lon_min"],
                config.BRAZIL_BBOX["lat_min"],
                config.BRAZIL_BBOX["lon_max"],
                config.BRAZIL_BBOX["lat_max"],
            ),
            "2025-01-01",
            "2025-01-17",
            fetch.TIMELAPSE_BANDS,
        )
    ]


def test_list_month_assets_translates_unmatched_band_error(monkeypatch):
    message = (
        "No STAC assets matched requested band(s): EVI, pixel_reliability. "
        "The BDC asset schema may have changed."
    )

    def fake_list_assets(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(prefetch, "list_assets", fake_list_assets)

    with pytest.raises(fetch.NoAssetsPublished) as exc_info:
        fetch.list_month_assets("2025-01")

    assert isinstance(exc_info.value, RuntimeError)
    assert str(exc_info.value) == message


def test_fetch_month_reports_missing_tile_dates_and_bands(tmp_path, monkeypatch):
    assets = [
        _asset("tile-a", "EVI", "2025-01-01"),
        _asset("tile-a", "pixel_reliability", "2025-01-01"),
        _asset("tile-b", "EVI", "2025-01-01"),
        _asset("tile-b", "pixel_reliability", "2025-01-01"),
        _asset("tile-b", "EVI", "2025-01-17"),
    ]
    monkeypatch.setattr(prefetch, "list_assets", lambda *args: assets)

    def fake_download(listed, cache_dir):
        cache_dir.mkdir(parents=True, exist_ok=True)
        for asset in listed:
            prefetch._destination_path(asset, cache_dir).write_bytes(b"cached")

    monkeypatch.setattr(prefetch, "_download_missing_assets", fake_download)
    monkeypatch.setattr(prefetch, "_remove_corrupt_files", lambda listed, cache_dir: [])

    result = fetch.fetch_month("2025-01", tmp_path)

    assert result.dates == ("2025-01-01", "2025-01-17")
    assert result.tiles == ("tile-a", "tile-b")
    assert result.downloaded == 5
    assert result.missing_items == (
        "tile-a/EVI/2025-01-17",
        "tile-a/pixel_reliability/2025-01-17",
        "tile-b/pixel_reliability/2025-01-17",
    )


def test_delete_month_tiles_removes_only_direct_matching_files(tmp_path):
    target_names = {
        f"TERRA_MODIS_tile_with_underscores_{band}_{date}.tif"
        for band in fetch.TIMELAPSE_BANDS
        for date in ("2025-01-01", "2025-01-17")
    }
    preserved_names = {
        "TERRA_MODIS_tile_EVI_2025-02-02.tif",
        "TERRA_MODIS_tile_notEVI_2025-01-01.tif",
        "TERRA_MODIS_tile_EVI_extra_2025-01-01.tif",
        "notes.txt",
    }
    for name in target_names | preserved_names:
        (tmp_path / name).write_bytes(b"data")
    nested = tmp_path / "nested"
    nested.mkdir()
    nested_target = nested / "TERRA_MODIS_tile_EVI_2025-01-01.tif"
    nested_target.write_bytes(b"data")
    matching_directory = tmp_path / "TERRA_MODIS_directory_EVI_2025-01-01.tif"
    matching_directory.mkdir()

    deleted = fetch.delete_month_tiles("2025-01", tmp_path)

    assert deleted == len(target_names)
    assert not any((tmp_path / name).exists() for name in target_names)
    assert all((tmp_path / name).exists() for name in preserved_names)
    assert nested_target.exists()
    assert matching_directory.is_dir()


def test_fetch_month_retries_a_corrupt_download_once(tmp_path, monkeypatch):
    asset = _asset("tile-a", "EVI", "2025-01-01")
    monkeypatch.setattr(prefetch, "list_assets", lambda *args: [asset])
    attempts = []

    def fake_download(downloaded_asset, destination):
        attempts.append(downloaded_asset)
        if len(attempts) == 1:
            destination.write_bytes(b"not a geotiff")
        else:
            _write_readable_geotiff(destination)

    monkeypatch.setattr(prefetch, "_download_asset", fake_download)

    result = fetch.fetch_month("2025-01", tmp_path)

    assert len(attempts) == 2
    assert result.downloaded == 1
    assert prefetch._is_readable_geotiff(prefetch._destination_path(asset, tmp_path))


def test_fetch_month_raises_when_retry_is_still_corrupt(tmp_path, monkeypatch):
    asset = _asset("tile-a", "EVI", "2025-01-01")
    monkeypatch.setattr(prefetch, "list_assets", lambda *args: [asset])
    attempts = []

    def fake_download(downloaded_asset, destination):
        attempts.append(downloaded_asset)
        destination.write_bytes(b"still not a geotiff")

    monkeypatch.setattr(prefetch, "_download_asset", fake_download)

    with pytest.raises(RuntimeError, match=r"TERRA_MODIS_tile-a_EVI_2025-01-01.tif"):
        fetch.fetch_month("2025-01", tmp_path)

    assert len(attempts) == 2
