from contextlib import contextmanager

import httpx
from fastapi.testclient import TestClient

from agro_predictor import config
from agro_predictor.labeler.app import create_app
from agro_predictor.labeler.imagery import (
    ImageryDate,
    ImageryNotFoundError,
    ImageryResult,
    bdc_sentinel,
)
from agro_predictor.labeler.imagery.bdc_sentinel import COLLECTION, BDCSentinelProvider
from agro_predictor.labeler.models import Annotation
from test_labeler_api import _annotate, _build, _next
from test_labeler_api import api_context as _api_context  # noqa: F401 - registers fixture


def _response(status_code, payload, url="https://example.test/stac"):
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request("GET", url),
    )


def test_bdc_dates_sorts_deduplicates_and_maps_cloud_cover(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _response(
            200,
            {
                "features": [
                    {
                        "id": "october-unknown",
                        "properties": {"datetime": "2025-10-16T10:00:00Z"},
                    },
                    {
                        "id": "september-cloudy",
                        "properties": {
                            "datetime": "2025-09-14T00:00:00Z",
                            "eo:cloud_cover": 30,
                        },
                    },
                    {
                        "id": "october-one",
                        "properties": {
                            "start_datetime": "2025-10-01T00:00:00Z",
                            "eo:cloud_cover": 12.5,
                        },
                    },
                    {
                        "id": "september-clear",
                        "properties": {
                            "datetime": "2025-09-14T23:00:00Z",
                            "eo:cloud_cover": 4,
                        },
                    },
                ]
            },
        )

    monkeypatch.setattr(bdc_sentinel.httpx, "post", fake_post)

    result = BDCSentinelProvider().dates(-47.8823, -15.7942, "2025-09-01", "2026-08-31")

    assert result == ImageryResult(
        dates=(
            ImageryDate("september-clear", "2025-09-14", 4.0),
            ImageryDate("october-one", "2025-10-01", 12.5),
            ImageryDate("october-unknown", "2025-10-16", None),
        ),
        warning=None,
    )
    assert calls == [
        (
            f"{config.BDC_STAC_URL}/search",
            {
                "json": {
                    "collections": [COLLECTION],
                    "intersects": {
                        "type": "Point",
                        "coordinates": [-47.8823, -15.7942],
                    },
                    "datetime": "2025-09-01T00:00:00Z/2026-08-31T23:59:59Z",
                    "limit": 100,
                },
                "timeout": 10,
            },
        )
    ]


def test_bdc_dates_failure_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    call_count = 0

    def timeout(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(bdc_sentinel.httpx, "post", timeout)
    provider = BDCSentinelProvider()

    first = provider.dates(-48, -16, "2025-09-01", "2026-08-31")
    second = provider.dates(-48, -16, "2025-09-01", "2026-08-31")

    assert first.dates == second.dates == ()
    assert first.warning == second.warning == "imagery request timed out"
    assert call_count == 2
    assert list((tmp_path / "data" / "labeler" / "imagery_cache").iterdir()) == []


def test_bdc_dates_cache_hit_skips_network(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    call_count = 0

    def fake_post(*_args, **_kwargs):
        nonlocal call_count
        call_count += 1
        return _response(
            200,
            {
                "features": [
                    {
                        "id": "cached-item",
                        "properties": {
                            "datetime": "2026-01-05T00:00:00Z",
                            "eo:cloud_cover": 8,
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(bdc_sentinel.httpx, "post", fake_post)
    provider = BDCSentinelProvider()

    first = provider.dates(-48.12349, -16.45649, "2025-09-01", "2026-08-31")
    second = provider.dates(-48.12349, -16.45649, "2025-09-01", "2026-08-31")

    assert second == first
    assert call_count == 1


def test_bdc_tile_uses_fetched_item_assets_and_item_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    get_calls = []
    reader_calls = []
    item_payload = {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": "S2-item",
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [[-48, -16], [-47, -16], [-47, -15], [-48, -15], [-48, -16]]
            ],
        },
        "bbox": [-48, -16, -47, -15],
        "properties": {"datetime": "2026-01-05T00:00:00Z"},
        "links": [],
        "assets": {
            "B04": {"href": "https://assets.test/red.tif", "type": "image/tiff"},
            "B03": {"href": "https://assets.test/green.tif", "type": "image/tiff"},
            "B02": {"href": "https://assets.test/blue.tif", "type": "image/tiff"},
            "thumbnail": {"href": "https://assets.test/preview.jpg", "type": "image/jpeg"},
        },
    }

    def fake_get(url, **kwargs):
        get_calls.append((url, kwargs))
        return _response(200, item_payload, url=url)

    class FakeImage:
        def post_process(self, **kwargs):
            assert kwargs == {"in_range": ((0, 3000),) * 3}
            return self

        def render(self, **kwargs):
            assert kwargs == {"img_format": "PNG"}
            return b"png-bytes"

    class FakeReader:
        def __init__(self, input_value, *, item, include_assets):
            reader_calls.append((input_value, item, include_assets))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def tile(self, x, y, z, **kwargs):
            assert (x, y, z) == (321, 456, 10)
            assert kwargs == {
                "assets": ("B04", "B03", "B02"),
                "asset_as_band": True,
            }
            return FakeImage()

    monkeypatch.setattr(bdc_sentinel.httpx, "get", fake_get)
    monkeypatch.setattr(bdc_sentinel.rio_tiler.io, "STACReader", FakeReader)
    provider = BDCSentinelProvider()

    assert provider.tile("S2-item", 10, 321, 456) == b"png-bytes"
    assert provider.item_bounds("S2-item") == (-48.0, -16.0, -47.0, -15.0)
    assert len(get_calls) == 1
    assert get_calls[0] == (
        f"{config.BDC_STAC_URL}/collections/{COLLECTION}/items/S2-item",
        {"timeout": 10},
    )
    assert reader_calls[0][0] is None
    assert reader_calls[0][2] == {"B04", "B03", "B02"}
    assert set(reader_calls[0][1].assets) == {"B04", "B03", "B02", "thumbnail"}


class FakeProvider:
    name = "fake"

    def __init__(self):
        self.date_calls = []
        self.bounds = (-48.0, -16.0, -47.0, -15.0)
        self.tile_error = None

    def dates(self, lon, lat, start, end):
        self.date_calls.append((lon, lat, start, end))
        return ImageryResult(
            dates=(ImageryDate("fake-item", "2024-01-15", 7.0),),
            warning=None,
        )

    def tile(self, item_id, z, x, y):
        if self.tile_error is not None:
            raise self.tile_error
        return b"fake-png"

    def item_bounds(self, item_id):
        return self.bounds


@contextmanager
def _route_client(tmp_path, provider):
    application = create_app(
        db_path=tmp_path / "imagery-labeler.sqlite",
        output_root=tmp_path,
        imagery_providers={provider.name: provider},
    )
    try:
        with TestClient(application) as client:
            yield client
    finally:
        application.state.engine.dispose()


def test_imagery_routes_return_dates_tilejson_and_png(tmp_path, make_run_dir):
    make_run_dir()
    provider = FakeProvider()
    with _route_client(tmp_path, provider) as client:
        _build(client, count=1)
        candidate = _next(client, "alice")

        dates = client.get(
            f"/api/candidates/{candidate['id']}/imagery-dates",
            params={"provider": "fake"},
        )
        tilejson = client.get("/api/imagery/fake/fake-item/tilejson")
        tile = client.get("/api/imagery/fake/fake-item/tiles/10/321/456.png")

    assert dates.status_code == 200
    assert dates.json() == {
        "provider": "fake",
        "dates": [{"item_id": "fake-item", "date": "2024-01-15", "cloud_cover": 7.0}],
        "warning": None,
    }
    assert len(provider.date_calls) == 1
    assert provider.date_calls[0][2:] == ("2023-09-14", "2024-08-28")
    assert tilejson.status_code == 200
    assert tilejson.json() == {
        "tilejson": "2.2.0",
        "tiles": ["/api/imagery/fake/fake-item/tiles/{z}/{x}/{y}.png"],
        "bounds": [-48.0, -16.0, -47.0, -15.0],
        "minzoom": 8,
        "maxzoom": 14,
    }
    assert tile.status_code == 200
    assert tile.content == b"fake-png"
    assert tile.headers["content-type"] == "image/png"
    assert tile.headers["cache-control"] == "public, max-age=86400"


def test_invalid_imagery_item_id_is_422_on_both_routes(tmp_path):
    provider = FakeProvider()
    with _route_client(tmp_path, provider) as client:
        tilejson = client.get("/api/imagery/fake/bad$item/tilejson")
        tile = client.get("/api/imagery/fake/bad$item/tiles/10/1/2.png")

    assert tilejson.status_code == 422
    assert tile.status_code == 422


def test_unknown_imagery_provider_is_404_on_all_routes(tmp_path, make_run_dir):
    make_run_dir()
    provider = FakeProvider()
    with _route_client(tmp_path, provider) as client:
        _build(client, count=1)
        candidate = _next(client, "alice")
        responses = [
            client.get(
                f"/api/candidates/{candidate['id']}/imagery-dates",
                params={"provider": "unknown"},
            ),
            client.get("/api/imagery/unknown/item/tilejson"),
            client.get("/api/imagery/unknown/item/tiles/10/1/2.png"),
        ]

    assert [response.status_code for response in responses] == [404, 404, 404]
    assert all(response.json() == {"detail": "Unknown imagery provider"} for response in responses)


def test_unknown_run_window_does_not_call_provider(tmp_path, make_run_dir):
    make_run_dir(short_form=True)
    provider = FakeProvider()
    with _route_client(tmp_path, provider) as client:
        _build(client, count=1)
        candidate = _next(client, "alice")
        response = client.get(
            f"/api/candidates/{candidate['id']}/imagery-dates",
            params={"provider": "fake"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "provider": "fake",
        "dates": [],
        "warning": "run window unknown",
    }
    assert provider.date_calls == []


def test_missing_imagery_item_and_out_of_bounds_tile_return_404(tmp_path):
    provider = FakeProvider()
    provider.bounds = None
    provider.tile_error = ImageryNotFoundError("outside bounds")
    with _route_client(tmp_path, provider) as client:
        tilejson = client.get("/api/imagery/fake/missing/tilejson")
        tile = client.get("/api/imagery/fake/missing/tiles/10/1/2.png")

    assert tilejson.status_code == 404
    assert tile.status_code == 404


def test_annotation_round_trips_imagery_provenance(request):
    client, application, _ = request.getfixturevalue("_api_context")
    _build(client, count=1)
    candidate = _next(client, "alice")

    response = _annotate(
        client,
        candidate["id"],
        "alice",
        "confirm",
        imagery_provider="bdc-s2",
        imagery_item_id="S2-item-2026-01-05",
        imagery_date="2026-01-05",
    )

    assert response["imagery_provider"] == "bdc-s2"
    assert response["imagery_item_id"] == "S2-item-2026-01-05"
    assert response["imagery_date"] == "2026-01-05"
    with application.state.session_factory() as session:
        annotation = session.get(Annotation, response["id"])
        assert annotation.imagery_provider == "bdc-s2"
        assert annotation.item_id == "S2-item-2026-01-05"
        assert annotation.date == "2026-01-05"
