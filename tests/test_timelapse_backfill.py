import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest
from affine import Affine

from agro_predictor import config
from agro_predictor.timelapse import backfill, composite, fetch, manifest, render
from agro_predictor.timelapse.grid import GridSpec

MONTH = "2020-01"


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")
    monkeypatch.setattr(config, "TIMELAPSE_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path / "output")


@pytest.fixture
def grid_spec():
    return GridSpec(
        grid_id="test-grid",
        crs_wkt="EPSG:4326",
        transform=Affine.identity(),
        width=1,
        height=1,
    )


@pytest.fixture
def successful_pipeline(monkeypatch):
    calls = {"fetch": [], "build": [], "verify": [], "delete": []}

    def fake_fetch(month, cache_dir):
        calls["fetch"].append((month, cache_dir))
        return fetch.FetchResult(
            month=month,
            dates=(f"{month}-01",),
            tiles=("h12v10",),
            downloaded=2,
            missing_items=(),
        )

    def fake_build(month, grid, cache_dir, destination):
        calls["build"].append((month, grid, cache_dir, destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"composite")
        return composite.CompositeStats(
            month=month,
            valid_px_frac=0.75,
            tiles_included=("h12v10",),
            dates_used=(f"{month}-01",),
        )

    def fake_verify(path, grid):
        calls["verify"].append((path, grid))
        return True

    def fake_delete(month, cache_dir):
        calls["delete"].append((month, cache_dir))
        return 2

    monkeypatch.setattr(
        backfill.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=backfill.MIN_FREE_BYTES),
    )
    monkeypatch.setattr(backfill.fetch, "fetch_month", fake_fetch)
    monkeypatch.setattr(backfill.composite, "build_month_composite", fake_build)
    monkeypatch.setattr(backfill.composite, "verify_composite", fake_verify)
    monkeypatch.setattr(backfill.fetch, "delete_month_tiles", fake_delete)
    monkeypatch.setattr(backfill, "month_is_open", lambda _month: False)
    return calls


def _record_composite_stage(grid_spec, state):
    destination = render.composite_path(MONTH)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(b"existing")
    month_manifest = manifest.load_manifest(MONTH, grid_spec.grid_id)
    manifest.mark_stage(
        month_manifest,
        "composite",
        state=state,
        path=str(destination),
        size=destination.stat().st_size,
    )


def test_process_month_skips_verified_done_composite(
    grid_spec,
    successful_pipeline,
):
    _record_composite_stage(grid_spec, "done")

    state = backfill.process_month(MONTH, grid_spec)

    assert state == "done"
    assert successful_pipeline["fetch"] == []
    assert successful_pipeline["build"] == []
    assert successful_pipeline["delete"] == []


def test_process_month_reprocesses_partial_manifest(grid_spec, successful_pipeline):
    _record_composite_stage(grid_spec, "partial")

    assert backfill.process_month(MONTH, grid_spec) == "done"
    assert len(successful_pipeline["fetch"]) == 1


def test_process_month_reprocesses_open_manifest(grid_spec, successful_pipeline):
    _record_composite_stage(grid_spec, "open")

    assert backfill.process_month(MONTH, grid_spec) == "done"
    assert len(successful_pipeline["fetch"]) == 1


def test_process_month_reprocesses_absent_manifest(grid_spec, successful_pipeline):
    assert not manifest.manifest_path(MONTH).exists()

    assert backfill.process_month(MONTH, grid_spec) == "done"
    assert len(successful_pipeline["fetch"]) == 1


def test_force_reprocesses_done_manifest(grid_spec, successful_pipeline):
    _record_composite_stage(grid_spec, "done")

    assert backfill.process_month(MONTH, grid_spec, force=True) == "done"
    assert len(successful_pipeline["fetch"]) == 1


def test_open_month_without_published_assets_is_skipped(
    grid_spec,
    successful_pipeline,
    monkeypatch,
    caplog,
):
    def raise_no_assets(*args):
        raise fetch.NoAssetsPublished("No STAC assets matched requested band(s): EVI")

    monkeypatch.setattr(backfill.fetch, "fetch_month", raise_no_assets)
    monkeypatch.setattr(backfill, "month_is_open", lambda _month: True)
    caplog.set_level(logging.INFO, logger="agro_predictor")

    state = backfill.process_month(MONTH, grid_spec)

    assert state == "open"
    assert f"{MONTH}: open, no composites published yet; skipping" in caplog.text
    month_manifest = manifest.load_manifest(MONTH, grid_spec.grid_id)
    assert month_manifest.data["stages"]["fetch"]["state"] == "pending"
    assert successful_pipeline["build"] == []
    assert successful_pipeline["verify"] == []
    assert successful_pipeline["delete"] == []


def test_closed_month_without_published_assets_raises(
    grid_spec,
    successful_pipeline,
    monkeypatch,
):
    error = fetch.NoAssetsPublished("No STAC assets matched requested band(s): EVI")

    def raise_no_assets(*args):
        raise error

    monkeypatch.setattr(backfill.fetch, "fetch_month", raise_no_assets)

    with pytest.raises(fetch.NoAssetsPublished) as exc_info:
        backfill.process_month(MONTH, grid_spec)

    assert exc_info.value is error


def test_verification_failure_does_not_delete_tiles(
    grid_spec,
    successful_pipeline,
    monkeypatch,
):
    monkeypatch.setattr(backfill.composite, "verify_composite", lambda _path, _grid: False)

    with pytest.raises(RuntimeError, match=r"verification failed.*2020-01"):
        backfill.process_month(MONTH, grid_spec)

    assert successful_pipeline["delete"] == []


def test_keep_tiles_skips_deletion(grid_spec, successful_pipeline):
    assert backfill.process_month(MONTH, grid_spec, keep_tiles=True) == "done"
    assert successful_pipeline["delete"] == []


def test_disk_preflight_fails_before_fetch(grid_spec, monkeypatch):
    fetch_calls = []
    monkeypatch.setattr(
        backfill.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=backfill.MIN_FREE_BYTES - 1),
    )
    monkeypatch.setattr(
        backfill.fetch,
        "fetch_month",
        lambda *args: fetch_calls.append(args),
    )

    with pytest.raises(RuntimeError, match=r"Insufficient free space.*bytes required"):
        backfill.process_month(MONTH, grid_spec)

    assert config.TIMELAPSE_CACHE_DIR.is_dir()
    assert fetch_calls == []


def test_run_backfill_renders_full_range_once_and_can_skip_rendering(
    grid_spec,
    monkeypatch,
):
    process_calls = []
    render_calls = []
    requested_months = ["2020-01", "2020-02", "2020-03"]
    monkeypatch.setattr(backfill.grid, "load_grid", lambda: grid_spec)
    monkeypatch.setattr(
        backfill,
        "process_month",
        lambda month, grid, **kwargs: process_calls.append((month, grid, kwargs)),
    )
    monkeypatch.setattr(
        backfill,
        "render_range",
        lambda processed_months, **kwargs: render_calls.append((processed_months, kwargs)),
    )

    backfill.run_backfill(
        requested_months,
        ufs=("MT",),
        render=True,
        keep_tiles=True,
        style="contrast",
        force=True,
    )

    assert [call[0] for call in process_calls] == requested_months
    assert all(call[2] == {"keep_tiles": True, "force": True} for call in process_calls)
    assert render_calls == [
        (
            requested_months,
            {
                "targets": {"national", "uf"},
                "ufs": ("MT",),
                "style_name": "contrast",
            },
        )
    ]

    render_calls.clear()
    backfill.run_backfill(requested_months, render=False)
    assert render_calls == []


def test_parallel_backfill_configures_worker_logging(grid_spec, monkeypatch):
    pool_calls = []

    def recording_pool_factory(workers, **kwargs):
        pool_calls.append((workers, kwargs))
        return ThreadPoolExecutor(workers, **kwargs)

    monkeypatch.setattr(backfill.grid, "load_grid", lambda: grid_spec)
    monkeypatch.setattr(backfill, "process_month", lambda *_args, **_kwargs: "done")

    backfill.run_backfill(
        [MONTH],
        render=False,
        workers=2,
        pool_factory=recording_pool_factory,
    )

    assert pool_calls == [
        (2, {"initializer": backfill._configure_worker_logging}),
    ]

    root_logger = logging.getLogger()
    previous_handlers = root_logger.handlers[:]
    previous_level = root_logger.level
    for handler in previous_handlers:
        root_logger.removeHandler(handler)
    try:
        backfill._configure_worker_logging()

        assert root_logger.level == logging.INFO
        assert len(root_logger.handlers) == 1
        handler = root_logger.handlers[0]
        assert handler.stream is backfill.sys.stdout
        assert handler.formatter._fmt == "%(message)s"
    finally:
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            handler.close()
        for handler in previous_handlers:
            root_logger.addHandler(handler)
        root_logger.setLevel(previous_level)


def test_parallel_backfill_matches_sequential_manifests(
    grid_spec,
    successful_pipeline,
    monkeypatch,
):
    requested_months = ["2020-01", "2020-02", "2020-03", "2020-04"]
    monkeypatch.setattr(backfill.grid, "load_grid", lambda: grid_spec)

    backfill.run_backfill(requested_months, render=False, force=True)
    sequential_manifests = {
        month: manifest.load_manifest(month, grid_spec.grid_id).data for month in requested_months
    }

    backfill.run_backfill(
        requested_months,
        render=False,
        force=True,
        workers=2,
        pool_factory=ThreadPoolExecutor,
    )
    parallel_manifests = {
        month: manifest.load_manifest(month, grid_spec.grid_id).data for month in requested_months
    }

    assert all(
        month_manifest["stages"]["composite"]["state"] == "done"
        for month_manifest in parallel_manifests.values()
    )
    for month in requested_months:
        for stage in sequential_manifests[month]["stages"].values():
            stage.pop("at")
        for stage in parallel_manifests[month]["stages"].values():
            stage.pop("at")
    assert parallel_manifests == sequential_manifests


def test_parallel_backfill_propagates_same_failure_as_sequential(
    grid_spec,
    successful_pipeline,
    monkeypatch,
):
    requested_months = ["2020-01", "2020-02", "2020-03", "2020-04"]
    failing_month = "2020-02"
    monkeypatch.setattr(backfill.grid, "load_grid", lambda: grid_spec)
    monkeypatch.setattr(
        backfill.composite,
        "verify_composite",
        lambda path, _grid: path.stem != failing_month,
    )

    with pytest.raises(RuntimeError) as sequential_error:
        backfill.run_backfill(requested_months, render=False, force=True)
    with pytest.raises(RuntimeError) as parallel_error:
        backfill.run_backfill(
            requested_months,
            render=False,
            force=True,
            workers=2,
            pool_factory=ThreadPoolExecutor,
        )

    assert type(parallel_error.value) is type(sequential_error.value)
    assert str(parallel_error.value) == str(sequential_error.value)


def test_month_is_open_at_and_around_boundary():
    # January 2025's last composite starts Jan 17, so its availability window
    # closes exactly on Feb 2 under the strict-greater-than rule.
    assert backfill.month_is_open("2025-01", today=date(2025, 2, 1)) is True
    assert backfill.month_is_open("2025-01", today=date(2025, 2, 2)) is False
    assert backfill.month_is_open("2025-01", today=date(2025, 2, 3)) is False
