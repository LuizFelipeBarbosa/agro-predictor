import argparse
import json

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS

from agro_predictor import config
from agro_predictor.timelapse import annotate, cli, counter, months, render
from agro_predictor.timelapse.grid import GridSpec


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")


@pytest.fixture
def grid():
    return GridSpec(
        grid_id="tiny-grid",
        crs_wkt=CRS.from_epsg(4326).to_wkt(),
        transform=Affine(250, 0, 0, 0, -250, 0),
        width=40,
        height=30,
        nodata=-3000,
    )


def _write_raster(path, grid, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=1,
        dtype="int16",
        nodata=grid.nodata,
        crs=grid.crs_wkt,
        transform=grid.transform,
    ) as destination:
        destination.write(values.astype(np.int16), 1)
    return path


def _constant_values(grid, value):
    return np.full((grid.height, grid.width), value, dtype=np.int16)


def _write_counter_baselines(grid, value=5000):
    for month_number in range(1, 13):
        _write_raster(
            counter.baseline_path(f"{month_number:02d}"),
            grid,
            _constant_values(grid, value),
        )


def _write_composite(grid, month, values):
    return _write_raster(render.composite_path(month), grid, values)


def _counter_values(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)["values"]


def _parse(*arguments):
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli.register(subparsers)
    return parser.parse_args(["timelapse", *arguments])


def test_build_baseline_averages_only_valid_pixels(grid):
    for month_number in range(1, 13):
        _write_composite(
            grid,
            f"2000-{month_number:02d}",
            _constant_values(grid, 1000),
        )

    for index, year in enumerate(counter.BASELINE_YEARS, start=1):
        values = _constant_values(grid, index * 1000)
        if year == "2000":
            values[0, 0] = grid.nodata
        values[0, 1] = grid.nodata
        _write_composite(grid, f"{year}-01", values)

    counter.build_baseline(grid)

    with rasterio.open(counter.baseline_path("01")) as source:
        baseline = source.read(1)
        assert source.dtypes == ("int16",)
        assert source.nodata == grid.nodata
    assert baseline[1, 1] == 3000
    assert baseline[0, 0] == 3500
    assert baseline[0, 1] == grid.nodata


def test_build_baseline_skips_missing_year_and_uses_available_sources(grid, capsys):
    for month_number in range(1, 13):
        _write_composite(
            grid,
            f"2000-{month_number:02d}",
            _constant_values(grid, 2400),
        )

    counter.build_baseline(grid)

    with rasterio.open(counter.baseline_path("01")) as source:
        assert np.all(source.read(1) == 2400)
    assert "no composite for 2001-01, skipping" in capsys.readouterr().out


def test_build_baseline_raises_when_calendar_month_has_no_sources(grid):
    with pytest.raises(ValueError, match="calendar month 01"):
        counter.build_baseline(grid)


def test_counter_converts_at_exact_persistence_threshold_and_computes_area(grid):
    _write_counter_baselines(grid)
    requested_months = months.month_range("2020-01", "2020-06")
    for month in requested_months:
        values = _constant_values(grid, 5000)
        values[0, :3] = 3000
        _write_composite(grid, month, values)

    output_path = counter.compute_counter(requested_months, grid)
    values = _counter_values(output_path)

    assert values["2020-05"] == 0.0
    assert values["2020-06"] == 0.2


def test_counter_recovery_resets_streak(grid):
    _write_counter_baselines(grid)
    requested_months = months.month_range("2020-01", "2020-10")
    for month in requested_months:
        values = _constant_values(grid, 5000)
        if month != "2020-04":
            values[0, 0] = 3000
        _write_composite(grid, month, values)

    values = _counter_values(counter.compute_counter(requested_months, grid))

    assert values["2020-09"] == 0.0
    assert values["2020-10"] == 0.1


def test_counter_holds_streak_for_missing_composite_and_nodata_baseline(grid):
    _write_counter_baselines(grid)
    may_baseline = _constant_values(grid, 5000)
    may_baseline[1, :2] = grid.nodata
    _write_raster(counter.baseline_path("05"), grid, may_baseline)

    requested_months = months.month_range("2020-01", "2020-08")
    for month in requested_months:
        if month == "2020-04":
            continue
        values = _constant_values(grid, 5000)
        values[0, :2] = 3000
        values[1, :2] = 3000
        _write_composite(grid, month, values)

    values = _counter_values(counter.compute_counter(requested_months, grid))

    assert "2020-04" not in values
    assert values["2020-05"] == 0.0
    assert values["2020-07"] == 0.1
    assert values["2020-08"] == 0.2


def test_counter_is_sticky_and_json_supports_step_lookup(grid):
    _write_counter_baselines(grid)
    requested_months = months.month_range("2020-01", "2020-08")
    for month in requested_months:
        if month == "2020-07":
            continue
        values = _constant_values(grid, 5000)
        if month <= "2020-06":
            values[0, 0] = 3000
        _write_composite(grid, month, values)

    output_path = counter.compute_counter(requested_months, grid)
    series = annotate.load_counter(output_path)

    assert series is not None
    assert series.label == counter.COUNTER_LABEL
    assert series.unit == "km²"
    assert series.values["2020-06"] == 0.1
    assert "2020-07" not in series.values
    assert annotate.counter_value(series, "2020-07") == 0.1
    assert series.values["2020-08"] == 0.1


def test_counter_requires_all_calendar_month_baselines(grid):
    _write_raster(counter.baseline_path("01"), grid, _constant_values(grid, 5000))

    with pytest.raises(ValueError, match="timelapse baseline"):
        counter.compute_counter(["2020-01"], grid)


def test_cli_baseline_dispatches_with_loaded_grid(grid, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)
    monkeypatch.setattr(cli.counter, "build_baseline", calls.append)

    result = cli.handle(_parse("baseline"))

    assert result == 0
    assert calls == [grid]


def test_cli_counter_dispatches_range_and_prints_output(grid, monkeypatch, tmp_path, capsys):
    calls = []
    output_path = tmp_path / "counter.json"
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)
    monkeypatch.setattr(
        cli.counter,
        "compute_counter",
        lambda requested_months, loaded_grid: calls.append(
            (requested_months, loaded_grid)
        )
        or output_path,
    )

    result = cli.handle(
        _parse("counter", "--from", "2020-01", "--to", "2020-02")
    )

    assert result == 0
    assert calls == [(["2020-01", "2020-02"], grid)]
    assert capsys.readouterr().out.strip() == str(output_path)


def test_cli_counter_requires_from_and_to_together(capsys):
    result = cli.handle(_parse("counter", "--from", "2020-01"))

    assert result == 1
    assert "--from and --to must be provided together" in capsys.readouterr().out


def test_cli_counter_surfaces_missing_baseline_error(grid, monkeypatch, capsys):
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)

    def raise_missing_baseline(_requested_months, _grid):
        raise ValueError("run `timelapse baseline` first")

    monkeypatch.setattr(cli.counter, "compute_counter", raise_missing_baseline)

    result = cli.handle(
        _parse("counter", "--from", "2020-01", "--to", "2020-01")
    )

    output = capsys.readouterr().out
    assert result == 1
    assert "run `timelapse baseline` first" in output
    assert "Traceback" not in output
