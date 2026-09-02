import argparse
import json
import logging
import warnings

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.timelapse import annotate, cli, counter, months, render
from agro_predictor.timelapse.grid import GridSpec


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")
    monkeypatch.setattr(
        counter,
        "national_mask",
        lambda grid, _decimation: np.ones((grid.height, grid.width), dtype=bool),
    )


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


def _write_raster(path, grid, values, *, dtype="int16"):
    path.parent.mkdir(parents=True, exist_ok=True)
    nodata = grid.nodata if dtype == "int16" else None
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=1,
        dtype=dtype,
        nodata=nodata,
        crs=grid.crs_wkt,
        transform=grid.transform,
    ) as destination:
        destination.write(values.astype(dtype), 1)
    return path


def _constant_values(grid, value):
    return np.full((grid.height, grid.width), value, dtype=np.int16)


def _write_counter_baselines(grid, value=5000, *, with_stats=False):
    for month_number in range(1, 13):
        calendar_month = f"{month_number:02d}"
        _write_raster(
            counter.baseline_path(calendar_month),
            grid,
            _constant_values(grid, value),
        )
        if with_stats:
            _write_raster(
                counter._baseline_stat_path(calendar_month, "n"),
                grid,
                _constant_values(grid, 5),
                dtype="uint8",
            )
            _write_raster(
                counter._baseline_stat_path(calendar_month, "mad"),
                grid,
                _constant_values(grid, 0),
            )
            _write_raster(
                counter._baseline_stat_path(calendar_month, "p75"),
                grid,
                _constant_values(grid, value),
            )


def _write_composite(grid, month, values):
    return _write_raster(render.composite_path(month), grid, values)


def _load_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _counter_values(outputs):
    with outputs.counter_json.open(encoding="utf-8") as source:
        return json.load(source)["values"]


def _write_strip_counter_scenario(grid, *, with_stats=False):
    _write_counter_baselines(grid, with_stats=with_stats)
    may_baseline = _constant_values(grid, 5000)
    may_baseline[2, 0] = grid.nodata
    _write_raster(counter.baseline_path("05"), grid, may_baseline)

    requested_months = months.month_range("2020-01", "2020-08")
    persistent_pixels = ((0, 0), (3, 1), (4, 2), (7, 3), (8, 4), (29, 5), (2, 0))
    for month in requested_months:
        if month == "2020-04":
            continue
        values = _constant_values(grid, 5000)
        for row, column in persistent_pixels:
            values[row, column] = 3000
        values[1, 0] = 5000 if month == "2020-05" else 3000
        _write_composite(grid, month, values)
    return requested_months


def _whole_grid_counter_values(months_list, grid, count_mask=None):
    streak = np.zeros((grid.height, grid.width), dtype=np.uint8)
    converted = np.zeros((grid.height, grid.width), dtype=bool)
    fill = render.FillState(grid)
    values = {}

    for month in months_list:
        composite_path = render.composite_path(month)
        if not composite_path.exists():
            continue

        with rasterio.open(composite_path) as source:
            composite = source.read(1).astype(np.int16, copy=False)
        fill.update(composite)
        del composite

        with rasterio.open(counter.baseline_path(month[-2:])) as source:
            baseline = source.read(1).astype(np.int16, copy=False)

        no_evidence = ~fill.valid | (baseline == grid.nodata)
        below = ~no_evidence & (fill.filled < (baseline - counter.THRESHOLD_EVI))
        not_below = ~no_evidence & ~below

        np.add(streak, 1, out=streak, where=below)
        np.minimum(streak, counter.PERSISTENCE_MONTHS, out=streak)
        streak[not_below] = 0
        converted |= streak >= counter.PERSISTENCE_MONTHS
        counted = converted if count_mask is None else converted & count_mask
        values[month] = round(float(counted.sum()) * 0.0625, 1)
        del baseline, no_evidence, below, not_below

    return values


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
        if year != "2000":
            values[0, 2] = grid.nodata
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
    assert baseline[0, 2] == 1000

    with rasterio.open(counter._baseline_stat_path("01", "n")) as source:
        contributing_years = source.read(1)
        assert source.dtypes == ("uint8",)
        assert source.nodata is None
    with rasterio.open(counter._baseline_stat_path("01", "mad")) as source:
        mad = source.read(1)
        assert source.dtypes == ("int16",)
        assert source.nodata == grid.nodata
    with rasterio.open(counter._baseline_stat_path("01", "p75")) as source:
        p75 = source.read(1)
        assert source.dtypes == ("int16",)
        assert source.nodata == grid.nodata

    assert contributing_years[1, 1] == 5
    assert mad[1, 1] == 1000
    assert p75[1, 1] == 4000
    assert contributing_years[0, 0] == 4
    assert mad[0, 0] == 1000
    assert p75[0, 0] == 4250
    assert contributing_years[0, 1] == 0
    assert mad[0, 1] == grid.nodata
    assert p75[0, 1] == grid.nodata
    assert contributing_years[0, 2] == 1
    assert mad[0, 2] == grid.nodata
    assert p75[0, 2] == grid.nodata


def test_stack_statistics_matches_numpy_nan_reference():
    rng = np.random.default_rng(20260902)
    nodata = -3000
    values = rng.integers(-2000, 8000, size=(5, 37, 53), dtype=np.int16)
    values[rng.random(values.shape) < 0.3] = nodata

    tied_values = np.array([123, 123, 456, 789, 789], dtype=np.int16)
    for valid_count in range(6):
        values[:, 0, valid_count] = nodata
        values[:valid_count, 0, valid_count] = tied_values[:valid_count]

    expected_count = np.count_nonzero(values != nodata, axis=0).astype(np.uint8)
    assert set(np.unique(expected_count)) == set(range(6))

    nan_stack = values.astype(np.float32)
    nan_stack[nan_stack == nodata] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        expected_mean = np.nanmean(nan_stack, axis=0)
        median = np.nanmedian(nan_stack, axis=0)
        expected_p75 = np.nanpercentile(nan_stack, 75, axis=0)
        expected_mad = np.nanmedian(np.abs(nan_stack - median), axis=0)
    expected_mad[expected_count < 2] = np.nan
    expected_p75[expected_count < 2] = np.nan

    count, mean, mad, p75 = counter._stack_statistics(values, nodata)

    assert count.dtype == np.uint8
    assert mean.dtype == np.float32
    assert mad.dtype == np.float32
    assert p75.dtype == np.float32
    np.testing.assert_array_equal(count, expected_count)
    mean_missing = expected_count == 0
    dispersion_missing = expected_count < 2
    np.testing.assert_array_equal(np.isnan(expected_mean), mean_missing)
    np.testing.assert_array_equal(np.isnan(mean), np.isnan(expected_mean))
    np.testing.assert_array_equal(np.isnan(expected_mad), dispersion_missing)
    np.testing.assert_array_equal(np.isnan(mad), np.isnan(expected_mad))
    np.testing.assert_array_equal(np.isnan(expected_p75), dispersion_missing)
    np.testing.assert_array_equal(np.isnan(p75), np.isnan(expected_p75))
    np.testing.assert_allclose(mean[~mean_missing], expected_mean[~mean_missing], rtol=0, atol=1e-4)
    np.testing.assert_allclose(
        mad[~dispersion_missing], expected_mad[~dispersion_missing], rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(
        p75[~dispersion_missing], expected_p75[~dispersion_missing], rtol=0, atol=1e-4
    )


def test_build_baseline_skips_missing_year_and_uses_available_sources(grid, caplog):
    for month_number in range(1, 13):
        _write_composite(
            grid,
            f"2000-{month_number:02d}",
            _constant_values(grid, 2400),
        )

    caplog.set_level(logging.INFO, logger="agro_predictor")
    counter.build_baseline(grid)

    with rasterio.open(counter.baseline_path("01")) as source:
        assert np.all(source.read(1) == 2400)
    assert "no composite for 2001-01, skipping" in caplog.text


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

    outputs = counter.compute_counter(requested_months, grid)
    values = _counter_values(outputs)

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


def test_v2_six_of_six_matches_v1_when_every_month_is_observed(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-08")
    for month_index, month in enumerate(requested_months):
        values = _constant_values(grid, 5000)
        values[0, 0] = 3000
        if month_index >= 2:
            values[0, 1] = 3000
        _write_composite(grid, month, values)

    v1_values = _counter_values(
        counter.compute_counter(requested_months, grid, output_dir=tmp_path / "v1")
    )
    v2_values = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "v2",
            detector=counter.DetectorParams(
                version="v2",
                mad_k=0,
                fraction=0,
                persistence_m=6,
                persistence_n=6,
            ),
        )
    )

    assert v2_values == v1_values


def test_v2_persistence_advances_only_on_observed_months(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-07")
    for month in requested_months:
        values = _constant_values(grid, 5000)
        values[0, 0] = grid.nodata if month == "2020-04" else 3000
        _write_composite(grid, month, values)

    v1_values = _counter_values(
        counter.compute_counter(requested_months, grid, output_dir=tmp_path / "v1")
    )
    v2_values = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "v2",
            detector=counter.DetectorParams(version="v2", mad_k=0, fraction=0),
        )
    )

    assert v1_values["2020-06"] == 0.1
    assert v2_values["2020-06"] == 0.0
    assert v2_values["2020-07"] == 0.1


def test_v2_m_of_n_persistence_counts_below_observations(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-06")
    below_months = {"2020-01", "2020-02", "2020-04", "2020-06"}
    for month in requested_months:
        values = _constant_values(grid, 5000)
        if month in below_months:
            values[0, 0] = 3000
        _write_composite(grid, month, values)

    four_of_six = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "four-of-six",
            detector=counter.DetectorParams(
                version="v2",
                mad_k=0,
                fraction=0,
                persistence_m=4,
                persistence_n=6,
            ),
        )
    )
    five_of_six = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "five-of-six",
            detector=counter.DetectorParams(
                version="v2",
                mad_k=0,
                fraction=0,
                persistence_m=5,
                persistence_n=6,
            ),
        )
    )

    assert four_of_six["2020-05"] == 0.0
    assert four_of_six["2020-06"] == 0.1
    assert five_of_six["2020-06"] == 0.0


def test_v2_loyo_excludes_judged_baseline_year_only(grid, tmp_path):
    _write_counter_baselines(grid, value=4600, with_stats=True)
    baseline_year_months = months.month_range("2002-01", "2002-06")
    later_months = months.month_range("2020-01", "2020-06")
    for month in [*baseline_year_months, *later_months]:
        values = _constant_values(grid, 5000)
        values[0, 0] = 3000
        _write_composite(grid, month, values)

    mean_params = counter.DetectorParams(version="v2", threshold_abs=1700, mad_k=0, fraction=0)
    loyo_params = counter.DetectorParams(
        version="v2", baseline_stat="loyo", threshold_abs=1700, mad_k=0, fraction=0
    )
    mean_baseline_year = _counter_values(
        counter.compute_counter(
            baseline_year_months,
            grid,
            output_dir=tmp_path / "mean-baseline-year",
            detector=mean_params,
        )
    )
    loyo_baseline_year = _counter_values(
        counter.compute_counter(
            baseline_year_months,
            grid,
            output_dir=tmp_path / "loyo-baseline-year",
            detector=loyo_params,
        )
    )
    mean_later_year = _counter_values(
        counter.compute_counter(
            later_months,
            grid,
            output_dir=tmp_path / "mean-later-year",
            detector=mean_params,
        )
    )
    loyo_later_year = _counter_values(
        counter.compute_counter(
            later_months,
            grid,
            output_dir=tmp_path / "loyo-later-year",
            detector=loyo_params,
        )
    )

    assert mean_baseline_year["2002-06"] == 0.0
    assert loyo_baseline_year["2002-06"] == 0.1
    assert loyo_later_year == mean_later_year
    assert loyo_later_year["2020-06"] == 0.0


def test_v2_p75_baseline_can_flag_when_mean_does_not(grid, tmp_path):
    baseline_values = [1000, 5000, 5000, 5000, 5000]
    for year, value in zip(counter.BASELINE_YEARS, baseline_values, strict=True):
        for month_number in range(1, 13):
            _write_composite(
                grid,
                f"{year}-{month_number:02d}",
                _constant_values(grid, value),
            )
    counter.build_baseline(grid)

    requested_months = months.month_range("2020-01", "2020-06")
    for month in requested_months:
        _write_composite(grid, month, _constant_values(grid, 3300))

    mean_values = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "mean",
            detector=counter.DetectorParams(version="v2", threshold_abs=1000, mad_k=0, fraction=0),
        )
    )
    p75_values = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "p75",
            detector=counter.DetectorParams(
                version="v2",
                baseline_stat="p75",
                threshold_abs=1000,
                mad_k=0,
                fraction=0,
            ),
        )
    )

    assert mean_values["2020-06"] == 0.0
    assert p75_values["2020-06"] == 75.0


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

    outputs = counter.compute_counter(requested_months, grid)
    series = annotate.load_counter(outputs.counter_json)

    assert series is not None
    assert series.label == counter.COUNTER_LABEL
    assert series.unit == "km²"
    assert series.values["2020-06"] == 0.1
    assert "2020-07" not in series.values
    assert annotate.counter_value(series, "2020-07") == 0.1
    assert series.values["2020-08"] == 0.1


def test_counter_strip_replay_matches_whole_grid_reference(grid, monkeypatch):
    requested_months = _write_strip_counter_scenario(grid)
    monkeypatch.setattr(
        counter,
        "national_mask",
        lambda *_args: pytest.fail("legacy unmasked replay should not load the national mask"),
    )

    expected = _whole_grid_counter_values(requested_months, grid)
    actual = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=512,
            mask_to_brazil=False,
        )
    )

    assert actual == expected


def test_counter_multiple_strips_match_single_strip_and_reference(grid, monkeypatch):
    requested_months = _write_strip_counter_scenario(grid)
    expected = _whole_grid_counter_values(requested_months, grid)
    single_strip = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=512,
            mask_to_brazil=False,
        )
    )

    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 2)
    multiple_strips = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            mask_to_brazil=False,
        )
    )

    assert multiple_strips == single_strip == expected


def test_counter_resumes_after_completed_strip(grid, monkeypatch):
    requested_months = _write_strip_counter_scenario(grid)
    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 2)
    uninterrupted = _counter_values(
        counter.compute_counter(requested_months, grid, strip_rows=4, resume=False)
    )

    write_checkpoint = counter._write_checkpoint

    def interrupt_before_second_checkpoint(path, **checkpoint):
        if checkpoint["next_strip"] == 2:
            raise RuntimeError("simulated interruption")
        write_checkpoint(path, **checkpoint)

    monkeypatch.setattr(counter, "_write_checkpoint", interrupt_before_second_checkpoint)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        counter.compute_counter(requested_months, grid, strip_rows=4, resume=False)

    checkpoint_path = config.TIMELAPSE_ROOT / "counter.partial.json"
    with checkpoint_path.open(encoding="utf-8") as source:
        checkpoint = json.load(source)
    expected_counts = dict.fromkeys(requested_months, 0)
    expected_counts["2020-07"] = 2
    expected_counts["2020-08"] = 3
    assert checkpoint["next_strip"] == 1
    assert checkpoint["counts"] == expected_counts
    assert checkpoint["window"] is None
    assert checkpoint["masked"] is True
    assert checkpoint["attribution"]["2020-01"] == 3

    monkeypatch.setattr(counter, "_write_checkpoint", write_checkpoint)
    resumed = _counter_values(counter.compute_counter(requested_months, grid, strip_rows=4))

    assert resumed == uninterrupted
    assert not checkpoint_path.exists()


def test_counter_discards_checkpoint_from_different_detector(grid, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    requested_months = _write_strip_counter_scenario(grid, with_stats=True)
    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 2)
    v2_detector = counter.DetectorParams(version="v2", mad_k=0, fraction=0)
    expected = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            output_dir=tmp_path / "expected",
            resume=False,
            detector=v2_detector,
        )
    )

    write_checkpoint = counter._write_checkpoint

    def interrupt_before_second_checkpoint(path, **checkpoint):
        if checkpoint["next_strip"] == 2:
            raise RuntimeError("simulated interruption")
        write_checkpoint(path, **checkpoint)

    output_dir = tmp_path / "replay"
    monkeypatch.setattr(counter, "_write_checkpoint", interrupt_before_second_checkpoint)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            output_dir=output_dir,
            resume=False,
        )

    checkpoint_path = output_dir / "counter.partial.json"
    assert _load_json(checkpoint_path)["detector_id"] == "v1"
    caplog.clear()

    monkeypatch.setattr(counter, "_write_checkpoint", write_checkpoint)
    actual = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            output_dir=output_dir,
            detector=v2_detector,
        )
    )

    assert actual == expected
    assert "does not match this replay; discarding it" in caplog.text


def test_counter_land_mask_restricts_tally(grid):
    requested_months = _write_strip_counter_scenario(grid)
    unmasked = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=512,
            mask_to_brazil=False,
        )
    )

    all_land = np.ones((grid.height, grid.width), dtype=bool)
    all_land_values = _counter_values(
        counter.compute_counter(requested_months, grid, strip_rows=512, land_mask=all_land)
    )
    assert all_land_values == unmasked

    partial_land = all_land.copy()
    partial_land[0, 0] = False
    partial_land[3, 1] = False
    partial_land_values = _counter_values(
        counter.compute_counter(requested_months, grid, strip_rows=512, land_mask=partial_land)
    )

    expected = _whole_grid_counter_values(requested_months, grid, count_mask=partial_land)
    assert partial_land_values == expected
    assert partial_land_values["2020-07"] < unmasked["2020-07"]
    assert partial_land_values["2020-08"] < unmasked["2020-08"]


def test_counter_uses_national_mask_by_default(grid, monkeypatch):
    requested_months = _write_strip_counter_scenario(grid)
    brazil_mask = np.zeros((grid.height, grid.width), dtype=bool)
    brazil_mask[0, 0] = True
    calls = []
    monkeypatch.setattr(
        counter,
        "national_mask",
        lambda loaded_grid, decimation: calls.append((loaded_grid, decimation)) or brazil_mask,
    )

    actual = _counter_values(counter.compute_counter(requested_months, grid))

    assert actual == _whole_grid_counter_values(requested_months, grid, count_mask=brazil_mask)
    assert calls == [(grid, 1)]


def test_counter_attributes_first_decline_and_groups_prodes_year(grid):
    _write_counter_baselines(grid)
    requested_months = months.month_range("2020-05", "2021-03")
    for month_index, month in enumerate(requested_months, start=1):
        values = _constant_values(grid, 5000)
        if month_index >= 3:
            values[0, 0] = 3000
        if month_index <= 4 or month_index >= 6:
            values[0, 1] = 3000
        _write_composite(grid, month, values)

    outputs = counter.compute_counter(requested_months, grid)
    detection = _counter_values(outputs)
    attribution = _load_json(outputs.attribution_json)

    assert detection[requested_months[6]] == 0.0
    assert detection[requested_months[7]] == 0.1
    assert detection[requested_months[10]] == 0.1
    assert attribution["by_month"][requested_months[2]] == 0.1
    assert attribution["by_month"][requested_months[5]] == 0.1
    assert attribution["by_month"][requested_months[4]] == 0.0
    assert attribution["by_calendar_year"] == {"2020": 0.1, "2021": 0.0}
    assert attribution["by_prodes_year"] == {"2020": 0.1, "2021": 0.1}
    assert attribution["pixel_area_km2"] == 0.0625
    assert attribution["masked"] is True


def test_counter_window_matches_full_grid_restricted_to_window_mask(grid, tmp_path):
    requested_months = _write_strip_counter_scenario(grid)
    replay_window = Window(0, 0, 8, 10)
    window_mask = np.ones((10, 8), dtype=bool)
    window_mask[0, 0] = False
    full_mask = np.zeros((grid.height, grid.width), dtype=bool)
    full_mask[:10, :8] = window_mask

    expected = _whole_grid_counter_values(requested_months, grid, count_mask=full_mask)
    actual = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=512,
            land_mask=window_mask,
            window=replay_window,
            output_dir=tmp_path / "window-output",
        )
    )

    assert actual == expected


def test_full_run_discards_window_checkpoint(grid, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    requested_months = _write_strip_counter_scenario(grid)
    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 2)
    replay_window = Window(0, 0, grid.width, 8)
    output_dir = config.TIMELAPSE_ROOT
    write_checkpoint = counter._write_checkpoint

    def interrupt_before_second_checkpoint(path, **checkpoint):
        if checkpoint["next_strip"] == 2:
            raise RuntimeError("simulated interruption")
        write_checkpoint(path, **checkpoint)

    monkeypatch.setattr(counter, "_write_checkpoint", interrupt_before_second_checkpoint)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            land_mask=np.ones((8, grid.width), dtype=bool),
            window=replay_window,
            output_dir=output_dir,
            resume=False,
        )

    checkpoint_path = output_dir / "counter.partial.json"
    assert _load_json(checkpoint_path)["window"] == [0, 0, grid.width, 8]

    monkeypatch.setattr(counter, "_write_checkpoint", write_checkpoint)
    actual = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            strip_rows=4,
            mask_to_brazil=False,
            output_dir=output_dir,
        )
    )

    assert actual == _whole_grid_counter_values(requested_months, grid)
    assert "does not match this replay; discarding it" in caplog.text


def test_detector_params_from_json_coerces_every_supported_field():
    params = counter.DetectorParams.from_json(
        json.dumps(
            {
                "version": "v2",
                "baseline_stat": "p75",
                "threshold_abs": "1600",
                "mad_k": "2.5",
                "fraction": "0.7",
                "persistence_m": "4",
                "persistence_n": "8",
                "demean_block_px": "64",
                "recovery_months": "3",
                "recovery_m": "2",
            }
        )
    )

    assert params == counter.DetectorParams(
        version="v2",
        baseline_stat="p75",
        threshold_abs=1600,
        mad_k=2.5,
        fraction=0.7,
        persistence_m=4,
        persistence_n=8,
        demean_block_px=64,
        recovery_months=3,
        recovery_m=2,
    )


def test_detector_params_from_json_rejects_unknown_keys_and_bool_ints():
    with pytest.raises(ValueError, match="unknown detector parameter 'surprise'"):
        counter.DetectorParams.from_json('{"surprise": 1}')
    with pytest.raises(ValueError, match="persistence_m.*bool"):
        counter.DetectorParams.from_json('{"persistence_m": true}')


@pytest.mark.parametrize(
    "kwargs",
    [
        {"version": "v3"},
        {"baseline_stat": "bogus"},
        {"persistence_n": 17},
        {"persistence_m": 7, "persistence_n": 6},
    ],
)
def test_detector_params_validates_configuration(kwargs):
    with pytest.raises(ValueError):
        counter.DetectorParams(**kwargs)


def test_detector_id_is_canonical_for_default_v1_and_stable_for_variants():
    assert counter.DetectorParams().detector_id() == "v1"
    assert counter.DetectorParams(baseline_stat="p75").detector_id() == "v1"

    threshold_variant = counter.DetectorParams(threshold_abs=1600)
    threshold_id = threshold_variant.detector_id()
    assert threshold_id != "v1"
    assert len(threshold_id) == 12
    assert set(threshold_id) <= set("0123456789abcdef")
    assert threshold_variant.detector_id() == threshold_id
    assert counter.DetectorParams(threshold_abs=1700).detector_id() != threshold_id


def test_pixel_area_km2_uses_grid_transform(grid):
    transformed_grid = GridSpec(
        grid_id=grid.grid_id,
        crs_wkt=grid.crs_wkt,
        transform=Affine(300, 0, 0, 0, -200, 0),
        width=grid.width,
        height=grid.height,
        nodata=grid.nodata,
    )

    assert counter.pixel_area_km2(transformed_grid) == pytest.approx(0.06)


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


def test_cli_counter_parses_detector_and_params():
    args = _parse(
        "counter",
        "--from",
        "2020-01",
        "--to",
        "2020-01",
        "--detector",
        "v2",
        "--params",
        '{"mad_k": 2}',
    )

    assert args.detector == "v2"
    assert args.params == '{"mad_k": 2}'


def test_cli_counter_dispatches_v2_detector_params(grid, monkeypatch, tmp_path):
    calls = []
    outputs = counter.CounterOutputs(
        counter_json=tmp_path / "counter.json",
        attribution_json=tmp_path / "counter_attribution.json",
    )
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)
    monkeypatch.setattr(
        cli.counter,
        "compute_counter",
        lambda _months, _grid, **kwargs: calls.append(kwargs) or outputs,
    )

    result = cli.handle(
        _parse(
            "counter",
            "--from",
            "2020-01",
            "--to",
            "2020-01",
            "--detector",
            "v2",
            "--params",
            '{"mad_k": 2}',
        )
    )

    assert result == 0
    assert calls[0]["detector"] == counter.DetectorParams(version="v2", mad_k=2.0)


def test_cli_counter_dispatches_range_and_prints_output(grid, monkeypatch, tmp_path, capsys):
    calls = []
    outputs = counter.CounterOutputs(
        counter_json=tmp_path / "counter.json",
        attribution_json=tmp_path / "counter_attribution.json",
    )
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)
    monkeypatch.setattr(
        cli.counter,
        "compute_counter",
        lambda requested_months, loaded_grid, **kwargs: (
            calls.append((requested_months, loaded_grid, kwargs)) or outputs
        ),
    )

    result = cli.handle(_parse("counter", "--from", "2020-01", "--to", "2020-02"))

    assert result == 0
    assert calls == [
        (
            ["2020-01", "2020-02"],
            grid,
            {
                "strip_rows": 1024,
                "land_mask": None,
                "mask_to_brazil": True,
                "window": None,
                "output_dir": None,
                "resume": True,
                "detector": counter.DetectorParams(),
            },
        )
    ]
    assert capsys.readouterr().out.splitlines() == [
        str(outputs.counter_json),
        str(outputs.attribution_json),
    ]


def test_cli_counter_passes_window_mask_and_replay_flags(grid, monkeypatch, tmp_path, capsys):
    calls = []
    grid_calls = []
    replay_window = Window(3, 4, 5, 6)
    state_land_mask = np.ones((6, 5), dtype=bool)
    outputs = counter.CounterOutputs(
        counter_json=tmp_path / "counter.json",
        attribution_json=tmp_path / "counter_attribution.json",
    )
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)
    monkeypatch.setattr(
        cli.grid,
        "state_window",
        lambda loaded_grid, uf: grid_calls.append(("window", loaded_grid, uf)) or replay_window,
    )
    monkeypatch.setattr(
        cli.grid,
        "state_mask",
        lambda loaded_grid, uf: grid_calls.append(("mask", loaded_grid, uf)) or state_land_mask,
    )
    monkeypatch.setattr(
        cli.counter,
        "compute_counter",
        lambda requested_months, loaded_grid, **kwargs: (
            calls.append((requested_months, loaded_grid, kwargs)) or outputs
        ),
    )

    result = cli.handle(
        _parse(
            "counter",
            "--from",
            "2020-01",
            "--to",
            "2020-02",
            "--window",
            "xx",
            "--no-mask",
            "--strip-rows",
            "512",
            "--no-resume",
        )
    )

    assert result == 0
    assert calls == [
        (
            ["2020-01", "2020-02"],
            grid,
            {
                "strip_rows": 512,
                "land_mask": state_land_mask,
                "mask_to_brazil": False,
                "window": replay_window,
                "output_dir": config.TIMELAPSE_ROOT / "windows" / "xx",
                "resume": False,
                "detector": counter.DetectorParams(),
            },
        )
    ]
    assert grid_calls == [("window", grid, "XX"), ("mask", grid, "XX")]
    assert capsys.readouterr().out.splitlines() == [
        str(outputs.counter_json),
        str(outputs.attribution_json),
    ]


def test_cli_counter_requires_from_and_to_together(capsys):
    result = cli.handle(_parse("counter", "--from", "2020-01"))

    assert result == 1
    assert "--from and --to must be provided together" in capsys.readouterr().out


def test_cli_counter_surfaces_missing_baseline_error(grid, monkeypatch, capsys):
    monkeypatch.setattr(cli.grid, "load_grid", lambda: grid)

    def raise_missing_baseline(_requested_months, _grid, **_kwargs):
        raise ValueError("run `timelapse baseline` first")

    monkeypatch.setattr(cli.counter, "compute_counter", raise_missing_baseline)

    result = cli.handle(_parse("counter", "--from", "2020-01", "--to", "2020-01"))

    output = capsys.readouterr().out
    assert result == 1
    assert "run `timelapse baseline` first" in output
    assert "Traceback" not in output


def _square_grid(size=64):
    return GridSpec(
        grid_id=f"square-{size}",
        crs_wkt=CRS.from_epsg(4326).to_wkt(),
        transform=Affine(250, 0, 0, 0, -250, 0),
        width=size,
        height=size,
        nodata=-3000,
    )


def test_v2_defaults_leave_detection_timing_unchanged(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-06")
    for month in requested_months:
        values = _constant_values(grid, 5000)
        values[0, 0] = 3000
        _write_composite(grid, month, values)

    detector = counter.DetectorParams(version="v2", mad_k=0, fraction=0)
    values = _counter_values(
        counter.compute_counter(
            requested_months,
            grid,
            output_dir=tmp_path / "v2-default-features",
            detector=detector,
        )
    )

    assert detector.demean_block_px == 0
    assert detector.recovery_months == 0
    assert list(values.values()) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.1]


def test_v2_regional_demeaning_suppresses_uniform_drought(monkeypatch, tmp_path):
    square_grid = _square_grid()
    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 64)
    _write_counter_baselines(square_grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-08")
    for month in requested_months:
        _write_composite(square_grid, month, _constant_values(square_grid, 3000))

    common_params = {"version": "v2", "mad_k": 0, "fraction": 0}
    raw_values = _counter_values(
        counter.compute_counter(
            requested_months,
            square_grid,
            strip_rows=64,
            output_dir=tmp_path / "raw-uniform-drought",
            detector=counter.DetectorParams(**common_params),
        )
    )
    demeaned_values = _counter_values(
        counter.compute_counter(
            requested_months,
            square_grid,
            strip_rows=64,
            output_dir=tmp_path / "demeaned-uniform-drought",
            detector=counter.DetectorParams(**common_params, demean_block_px=64),
        )
    )

    expected_area = square_grid.width * square_grid.height * counter.pixel_area_km2(square_grid)
    assert raw_values["2020-08"] == expected_area
    assert all(value == 0.0 for value in demeaned_values.values())


def test_v2_regional_demeaning_preserves_local_decline(monkeypatch, tmp_path):
    square_grid = _square_grid()
    monkeypatch.setattr(counter, "STRIP_ALIGNMENT", 64)
    _write_counter_baselines(square_grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-08")
    for month in requested_months:
        values = _constant_values(square_grid, 5000)
        values[0, 0] = 3000
        _write_composite(square_grid, month, values)

    common_params = {"version": "v2", "mad_k": 0, "fraction": 0}
    for output_name, demean_block_px in (("raw-local", 0), ("demeaned-local", 64)):
        values = _counter_values(
            counter.compute_counter(
                requested_months,
                square_grid,
                strip_rows=64,
                output_dir=tmp_path / output_name,
                detector=counter.DetectorParams(
                    **common_params,
                    demean_block_px=demean_block_px,
                ),
            )
        )
        assert values["2020-08"] == round(counter.pixel_area_km2(square_grid), 1)


def test_v2_recovery_reverts_fully_green_pixel(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-12")
    for month_index, month in enumerate(requested_months):
        values = _constant_values(grid, 5000)
        if month_index < 6:
            values[0, 0] = 3000
        _write_composite(grid, month, values)

    outputs = counter.compute_counter(
        requested_months,
        grid,
        output_dir=tmp_path / "reverted",
        detector=counter.DetectorParams(
            version="v2",
            mad_k=0,
            fraction=0,
            recovery_months=6,
            recovery_m=4,
        ),
    )

    assert all(value == 0.0 for value in _counter_values(outputs).values())
    attribution = _load_json(outputs.attribution_json)
    assert all(value == 0.0 for value in attribution["by_month"].values())


def test_v2_recovery_confirms_persistent_loss_after_full_window(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2020-12")
    for month in requested_months:
        values = _constant_values(grid, 5000)
        values[0, 0] = 3000
        _write_composite(grid, month, values)

    outputs = counter.compute_counter(
        requested_months,
        grid,
        output_dir=tmp_path / "confirmed",
        detector=counter.DetectorParams(
            version="v2",
            mad_k=0,
            fraction=0,
            recovery_months=6,
            recovery_m=4,
        ),
    )

    values = _counter_values(outputs)
    assert all(values[month] == 0.0 for month in requested_months[:-1])
    expected_area = round(counter.pixel_area_km2(grid), 1)
    assert values["2020-12"] == expected_area
    attribution = _load_json(outputs.attribution_json)["by_month"]
    assert attribution["2020-01"] == expected_area
    assert attribution["2020-12"] == 0.0


def test_v2_recovery_uses_fresh_attribution_after_reversion(grid, tmp_path):
    _write_counter_baselines(grid, with_stats=True)
    requested_months = months.month_range("2020-01", "2021-12")
    for month_index, month in enumerate(requested_months):
        values = _constant_values(grid, 5000)
        if month_index < 6 or month_index >= 12:
            values[0, 0] = 3000
        _write_composite(grid, month, values)

    outputs = counter.compute_counter(
        requested_months,
        grid,
        output_dir=tmp_path / "reverted-then-confirmed",
        detector=counter.DetectorParams(
            version="v2",
            mad_k=0,
            fraction=0,
            recovery_months=6,
            recovery_m=4,
        ),
    )

    values = _counter_values(outputs)
    assert all(values[month] == 0.0 for month in requested_months[:-1])
    expected_area = round(counter.pixel_area_km2(grid), 1)
    assert values["2021-12"] == expected_area
    attribution = _load_json(outputs.attribution_json)["by_month"]
    assert attribution["2020-01"] == 0.0
    assert attribution["2021-01"] == expected_area
    assert attribution["2021-12"] == 0.0


def test_detector_params_validates_recovery_and_demeaning():
    with pytest.raises(ValueError, match="recovery_m must be no greater than recovery_months"):
        counter.DetectorParams(version="v2", recovery_months=3, recovery_m=4)
    with pytest.raises(ValueError, match="demean_block_px must be a multiple of 64"):
        counter.DetectorParams(version="v2", demean_block_px=100)

    assert counter.DetectorParams(version="v2", demean_block_px=0).demean_block_px == 0
    assert counter.DetectorParams(version="v2", demean_block_px=64).demean_block_px == 64


@pytest.mark.parametrize(
    "override",
    [
        {"demean_block_px": 64},
        {"recovery_months": 7},
        {"recovery_m": 4},
        {"recovery_green_fraction": 0.9},
    ],
)
def test_v2_detector_id_includes_demeaning_and_recovery_fields(override):
    base_params = {
        "version": "v2",
        "recovery_months": 6,
        "recovery_m": 3,
    }

    assert (
        counter.DetectorParams(**base_params).detector_id()
        != counter.DetectorParams(**(base_params | override)).detector_id()
    )
