import csv
import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agro_predictor.timelapse import counter

_HAS_DETECTOR_ARGUMENT = "detector" in inspect.signature(counter.compute_counter).parameters
try:
    from agro_predictor.timelapse.counter import DetectorParams as _NativeDetectorParams
except ImportError:
    _NativeDetectorParams = None

if _NativeDetectorParams is not None and _HAS_DETECTOR_ARGUMENT:
    DetectorParams = _NativeDetectorParams
else:

    @dataclass(frozen=True)
    class DetectorParams:
        """Test compatibility definition for the detector interface landing concurrently."""

        version: str = "v1"
        baseline_stat: str = "mean"
        threshold_abs: int = 1500
        mad_k: float = 3.0
        fraction: float = 0.65
        persistence_m: int = 6
        persistence_n: int = 6
        demean_block_px: int = 0
        recovery_months: int = 0
        recovery_m: int = 0

        def detector_id(self) -> str:
            payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
            return f"detector-{hashlib.sha256(payload.encode()).hexdigest()[:12]}"

        @classmethod
        def from_json(cls, text: str) -> "DetectorParams":
            return cls(**json.loads(text))


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "sweep_counter_params.py"
SPEC = importlib.util.spec_from_file_location("sweep_counter_params", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
sweep_counter_params = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sweep_counter_params
SPEC.loader.exec_module(sweep_counter_params)

# Use the real interface when present and the test-local compatibility class otherwise.
sweep_counter_params.DetectorParams = DetectorParams


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _synthetic_prodes() -> dict:
    return {
        "cerrado_biennial_until": 2004,
        "series": {
            "amazon": {"PA": {"2001": 2.0, "2002": 4.0, "2003": 6.0}},
            "cerrado": {"MT": {"2002": 8.0, "2004": 12.0, "2005": 3.0}},
        },
    }


def _install_fake_run_dependencies(monkeypatch, tmp_path, calls):
    prodes_path = tmp_path / "benchmarks" / "prodes_annual.json"
    _write_json(prodes_path, _synthetic_prodes())
    monkeypatch.setattr(sweep_counter_params, "PRODES_PATH", prodes_path)

    national_grid = object()
    monkeypatch.setattr(sweep_counter_params, "load_grid", lambda: national_grid)
    monkeypatch.setattr(
        sweep_counter_params,
        "state_window",
        lambda loaded_grid, uf: (loaded_grid, f"window-{uf}"),
    )
    monkeypatch.setattr(
        sweep_counter_params,
        "state_mask",
        lambda loaded_grid, uf: np.ones((1, 1), dtype=bool),
    )

    def fake_compute_counter(months, loaded_grid, **kwargs):
        assert "detector" in kwargs
        assert loaded_grid is national_grid
        output_dir = kwargs["output_dir"]
        counter_json = output_dir / "counter.json"
        attribution_json = output_dir / "attribution.json"
        _write_json(
            counter_json,
            {"label": "Loss", "unit": "km2", "values": {"2000-12": 0, "2001-12": 1}},
        )
        _write_json(
            attribution_json,
            {
                "by_prodes_year": {"2001": 1, "2002": 2, "2003": 3},
                "by_calendar_year": {"2001": 1, "2002": 2, "2003": 3},
            },
        )
        calls.append(
            {
                "months": months,
                "window": kwargs["window"],
                "land_mask": kwargs["land_mask"],
                "detector": kwargs["detector"],
            }
        )
        return SimpleNamespace(counter_json=counter_json, attribution_json=attribution_json)

    monkeypatch.setattr(sweep_counter_params, "compute_counter", fake_compute_counter)
    return national_grid


def test_counter_compatibility_path_matches_current_interface():
    if _NativeDetectorParams is not None and _HAS_DETECTOR_ARGUMENT:
        assert DetectorParams is _NativeDetectorParams
    else:
        assert DetectorParams.__module__ == __name__


def test_parameter_grid_builds_product_and_drops_invalid_persistence():
    result = sweep_counter_params.parameter_grid(
        {
            "baseline_stat": ["mean", "p75"],
            "persistence_m": [6, 8],
            "persistence_n": [6, 9],
        }
    )

    assert len(result) == 6
    assert all(params.persistence_m <= params.persistence_n for params in result)
    assert {params.baseline_stat for params in result} == {"mean", "p75"}
    assert all(params.threshold_abs == 1500 for params in result)


def test_prodes_state_annual_splits_cerrado_and_allows_missing_biomes():
    prodes = _synthetic_prodes()

    assert sweep_counter_params.prodes_state_annual(prodes, "mt") == {
        2001: 4.0,
        2002: 4.0,
        2003: 6.0,
        2004: 6.0,
        2005: 3.0,
    }
    assert sweep_counter_params.prodes_state_annual(prodes, "MT", split_biennial=False) == {
        2002: 8.0,
        2004: 12.0,
        2005: 3.0,
    }
    assert sweep_counter_params.prodes_state_annual(prodes, "PA") == {
        2001: 2.0,
        2002: 4.0,
        2003: 6.0,
    }
    assert sweep_counter_params.prodes_state_annual(prodes, "AC") == {}


def test_score_run_computes_ratios_correlations_excesses_and_top_years(tmp_path):
    counter_json = tmp_path / "counter.json"
    attribution_json = tmp_path / "attribution.json"
    attribution = {
        2001: 10.0,
        2002: 20.0,
        2003: 20.0,
        2004: 30.0,
        2014: 5.0,
        2015: 7.0,
        2016: 20.0,
        2017: 9.0,
        2018: 11.0,
        2023: 4.0,
        2024: 6.0,
        2025: 18.0,
        2026: 10.0,
        2027: 12.0,
    }
    prodes = {year: value * 2 for year, value in attribution.items()}
    _write_json(
        counter_json,
        {
            "values": {
                "2000-12": 0.0,
                "2001-12": 2.0,
                "2002-12": 6.0,
                "2003-12": 10.0,
                "2004-12": 16.0,
                "2028-01": 728.0,
            }
        },
    )
    _write_json(
        attribution_json,
        {
            "by_prodes_year": {str(year): value for year, value in attribution.items()},
            "by_calendar_year": {},
        },
    )

    result = sweep_counter_params.score_run(counter_json, attribution_json, prodes)

    assert set(result) == set(sweep_counter_params.SCORE_FIELDS)
    assert result["total_km2"] == 728.0
    assert result["prodes_total_km2"] == 364.0
    assert result["total_ratio"] == 2.0
    assert result["r_detection_prodes_year"] == pytest.approx(1.0)
    assert result["r_attribution_prodes_year"] == pytest.approx(1.0)
    assert result["excess_2016"] == 12.0
    assert result["excess_2025"] == 10.0
    assert result["early_ratio"] == 0.5
    assert result["top3_years"] == "2004,2002,2003"

    _write_json(
        attribution_json,
        {
            "by_prodes_year": {"2020": 1.0, "2021": 2.0, "2022": 3.0},
            "by_calendar_year": {},
        },
    )
    imperfect = sweep_counter_params.score_run(
        counter_json,
        attribution_json,
        {2020: 1.0, 2021: 3.0, 2022: 2.0},
    )
    assert imperfect["r_attribution_prodes_year"] == pytest.approx(0.5)


def test_run_sweep_writes_rows_and_resumes_without_recomputation(tmp_path, monkeypatch):
    calls = []
    national_grid = _install_fake_run_dependencies(monkeypatch, tmp_path, calls)
    params_grid = sweep_counter_params.parameter_grid({"threshold_abs": [1000, 1500]})
    out_dir = tmp_path / "sweep-output"

    csv_path = sweep_counter_params.run_sweep(
        ["MT", "pa"],
        params_grid,
        months=["2000-02", "2000-03"],
        out_dir=out_dir,
        strip_rows=512,
    )

    with csv_path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        assert reader.fieldnames == [
            "uf",
            "detector_id",
            *(field.name for field in fields(DetectorParams)),
            *sweep_counter_params.SCORE_FIELDS,
            "seconds",
        ]
    assert len(rows) == 4
    assert {(row["uf"], row["threshold_abs"]) for row in rows} == {
        ("MT", "1000"),
        ("MT", "1500"),
        ("PA", "1000"),
        ("PA", "1500"),
    }
    assert len(calls) == 4
    assert all(call["window"][0] is national_grid for call in calls)
    assert (out_dir / "sweep.md").is_file()

    second_path = sweep_counter_params.run_sweep(
        ["MT", "PA"],
        params_grid,
        months=["2000-02", "2000-03"],
        out_dir=out_dir,
        strip_rows=512,
    )
    with second_path.open(encoding="utf-8", newline="") as source:
        assert len(list(csv.DictReader(source))) == 4
    assert len(calls) == 4


def test_main_baseline_only_check_avoids_grid_and_counter_io(tmp_path, monkeypatch, capsys):
    grid_path = tmp_path / "grid.json"
    _write_json(grid_path, {"threshold_abs": [1000, 1500]})

    def unexpected_call(*args, **kwargs):
        pytest.fail("baseline-only check touched the counter data path")

    monkeypatch.setattr(sweep_counter_params, "load_grid", unexpected_call)
    monkeypatch.setattr(sweep_counter_params, "compute_counter", unexpected_call)

    result = sweep_counter_params.main(
        [
            "--ufs",
            "mt,PA",
            "--grid",
            str(grid_path),
            "--from",
            "2000-02",
            "--to",
            "2000-04",
            "--out",
            str(tmp_path / "unused-output"),
            "--baseline-only-check",
        ]
    )

    assert result == 0
    assert capsys.readouterr().out == "months=3 parameter_combinations=2\n"
    assert not (tmp_path / "unused-output").exists()


def test_main_full_path_writes_sweep_csv(tmp_path, monkeypatch):
    calls = []
    _install_fake_run_dependencies(monkeypatch, tmp_path, calls)
    grid_path = tmp_path / "grid.json"
    out_dir = tmp_path / "main-output"
    _write_json(grid_path, {"threshold_abs": [1250]})

    result = sweep_counter_params.main(
        [
            "--ufs",
            "mt",
            "--grid",
            str(grid_path),
            "--from",
            "2000-02",
            "--to",
            "2000-03",
            "--out",
            str(out_dir),
            "--strip-rows",
            "512",
        ]
    )

    assert result == 0
    assert (out_dir / "sweep.csv").is_file()
    assert len(calls) == 1
    assert calls[0]["months"] == ["2000-02", "2000-03"]
