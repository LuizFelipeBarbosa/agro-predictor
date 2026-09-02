import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "score_ground_truth.py"
SPEC = importlib.util.spec_from_file_location("score_ground_truth", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
score_ground_truth = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = score_ground_truth
SPEC.loader.exec_module(score_ground_truth)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_year_sweep(path: Path) -> None:
    (path / "2007-driver.log").parent.mkdir(parents=True, exist_ok=True)
    (path / "2007-driver.log").write_text("not a year directory", encoding="utf-8")
    for year in (2023, 2024, 2025):
        multiplier = year - 2022
        stats = {
            "Soybean": {"km2": 10.0 * multiplier, "pct": 1.0},
            "Soy_Corn": {"km2": 1.0 * multiplier, "pct": 1.0},
            "Soy_Sorghum": {"km2": 0.5 * multiplier, "pct": 1.0},
            "Sugarcane": {"km2": 4.0 * multiplier, "pct": 1.0},
            "Rice": {"km2": 3.0 * multiplier, "pct": 1.0},
            "Coffee": {"km2": 2.0 * multiplier, "pct": 1.0},
            "Cotton": {"km2": 1.0 * multiplier, "pct": 1.0},
            "Forest": {"km2": 100.0 * multiplier, "pct": 1.0},
            "Pasture": {"km2": 50.0 * multiplier, "pct": 1.0},
        }
        _write_json(
            path / str(year) / f"national_legend_{year}.json",
            {"stats": stats},
        )
    (path / "2026").mkdir()


def _write_counter(path: Path) -> None:
    values = {}
    cumulative = 0.0
    for year in range(2013, 2027):
        last_month = 7 if year == 2026 else 12
        for month in range(1, last_month + 1):
            cumulative += float((year - 2010) * 10 + month)
            values[f"{year}-{month:02d}"] = cumulative
    _write_json(path, {"label": "Loss", "unit": "km2", "values": values})


def _national(values: dict[str, float]) -> dict[str, dict[str, float]]:
    return {"BR": values}


def _write_synthetic_repo(root: Path) -> None:
    _write_year_sweep(root / "output" / "year-sweep")
    _write_counter(root / "data" / "timelapse" / "counter.json")

    years = {str(year): float(year - 2022) for year in (2023, 2024, 2025)}
    conab = {
        "series": {
            "soy": _national({year: value * 11.5 for year, value in years.items()}),
            "sugarcane": _national({year: value * 4 for year, value in years.items()}),
            "rice": _national({year: value * 3 for year, value in years.items()}),
            "coffee": _national({year: value * 2 for year, value in years.items()}),
            "cotton": _national(years),
        }
    }
    mapbiomas = {
        "series": {
            "Soybean": _national({year: value * 11.5 for year, value in years.items()}),
            "Rice": _national({year: value * 3 for year, value in years.items()}),
            "Forest": _national({year: value * 100 for year, value in years.items()}),
            "Pasture": _national({year: value * 50 for year, value in years.items()}),
            "Agriculture": _national({year: value * 21.5 for year, value in years.items()}),
        }
    }
    _write_json(root / "benchmarks" / "conab_state_series.json", conab)
    _write_json(root / "benchmarks" / "mapbiomas_state_series.json", mapbiomas)

    prodes_years = {str(year): float(year - 2010) for year in range(2013, 2026)}
    prodes = {
        "cerrado_biennial_until": 2012,
        "series": {"amazon": _national(prodes_years), "cerrado": _national({})},
    }
    _write_json(root / "benchmarks" / "prodes_annual.json", prodes)
    _write_json(
        root / "output" / "example-run" / "validation" / "accuracy.json",
        {
            "overall_accuracy": 0.8,
            "kappa": 0.7,
            "n_points": 20,
            "points_csv": "points.csv",
            "area_weighted": {"overall_accuracy": 0.75},
        },
    )


def test_load_model_series_sums_soy_rotations_and_ignores_non_year_entries(tmp_path):
    year_sweep = tmp_path / "year-sweep"
    _write_year_sweep(year_sweep)

    result = score_ground_truth.load_model_series(year_sweep)

    assert result["soy"] == {2023: 11.5, 2024: 23.0, 2025: 34.5}
    assert result["cropland"] == {2023: 21.5, 2024: 43.0, 2025: 64.5}
    assert 2026 not in result["forest"]


def test_compare_reports_hand_computed_correlation_and_ratios():
    result = score_ground_truth.compare(
        {2020: 2.0, 2021: 4.0, 2022: 6.0, 2024: 100.0},
        {2020: 1.0, 2021: 2.0, 2022: 3.0, 2023: 10.0},
    )

    assert result == {
        "years": [2020, 2021, 2022],
        "n": 3,
        "r": pytest.approx(1.0),
        "level_ratio_mean": pytest.approx(2.0),
        "level_ratio_median": pytest.approx(2.0),
        "model_total": 12.0,
        "reference_total": 6.0,
    }
    assert score_ground_truth.compare({2020: 1.0}, {2020: 2.0})["r"] is None


def test_prodes_annual_splits_biennial_cerrado_totals():
    prodes = {
        "cerrado_biennial_until": 2004,
        "series": {
            "amazon": {"BR": {str(year): 10.0 for year in range(2001, 2006)}},
            "cerrado": {"BR": {"2002": 8.0, "2004": 12.0, "2005": 3.0}},
        },
    }

    assert score_ground_truth.prodes_annual(prodes, split_biennial=True) == {
        2001: 14.0,
        2002: 14.0,
        2003: 16.0,
        2004: 16.0,
        2005: 13.0,
    }
    assert score_ground_truth.prodes_annual(prodes, split_biennial=False) == {
        2001: 10.0,
        2002: 18.0,
        2003: 10.0,
        2004: 22.0,
        2005: 13.0,
    }


def test_load_counter_annual_uses_exact_calendar_and_prodes_boundaries(tmp_path):
    counter_path = tmp_path / "counter.json"
    _write_json(
        counter_path,
        {
            "values": {
                "2019-07": 5.0,
                "2019-12": 10.0,
                "2020-07": 25.0,
                "2020-12": 40.0,
                "2021-07": 60.0,
                "2021-12": 70.0,
            }
        },
    )

    assert score_ground_truth.load_counter_annual(counter_path, "calendar") == {
        2020: 30.0,
        2021: 30.0,
    }
    assert score_ground_truth.load_counter_annual(counter_path, "prodes") == {
        2020: 20.0,
        2021: 35.0,
    }
    with pytest.raises(ValueError, match="unknown counter convention"):
        score_ground_truth.load_counter_annual(counter_path, "crop")


def _gate_scorecard() -> dict:
    return {
        "crops": {
            "soy|conab": {
                "r": 0.98,
                "level_ratio_mean": 1.2,
            }
        },
        "counter": {
            "total_vs_prodes": 1.02,
            "annual_r": {"prodes": 0.5},
            "drought_excess": {"2016": 1.4, "2025": 1.8},
        },
    }


def test_check_gates_passes_and_reports_each_failed_threshold():
    passing = {
        "crops": {
            "soy|conab": {
                "r_min": 0.95,
                "level_ratio_mean_min": 1.0,
                "level_ratio_mean_max": 1.3,
            }
        },
        "counter": {
            "total_vs_prodes_min": 0.9,
            "total_vs_prodes_max": 1.1,
            "annual_r_prodes_min": 0.4,
            "drought_excess_max": 2.0,
        },
    }
    assert score_ground_truth.check_gates(_gate_scorecard(), passing) == []

    failing = {
        "crops": {"soy|conab": {"r_min": 0.99, "level_ratio_mean_max": 1.1}},
        "counter": {
            "total_vs_prodes_max": 1.0,
            "annual_r_prodes_min": 0.6,
            "drought_excess_max": 1.5,
        },
    }
    failures = score_ground_truth.check_gates(_gate_scorecard(), failing)

    assert len(failures) == 5
    assert any("soy|conab r" in failure for failure in failures)
    assert any("drought_excess.2025" in failure for failure in failures)


def test_check_gates_rejects_unknown_keys():
    with pytest.raises(ValueError, match="mystery"):
        score_ground_truth.check_gates(_gate_scorecard(), {"counter": {"mystery": 1.0}})


def test_main_writes_outputs_and_returns_gate_statuses(tmp_path, capsys):
    _write_synthetic_repo(tmp_path)
    strict_gates = tmp_path / "strict.json"
    passing_gates = tmp_path / "passing.json"
    _write_json(strict_gates, {"crops": {"soy|conab": {"r_min": 1.1}}})
    _write_json(passing_gates, {"crops": {"soy|conab": {"r_min": 0.9}}})
    base_arguments = [
        "--root",
        str(tmp_path),
        "--label",
        "synthetic",
        "--out",
        "scorecards",
    ]

    assert score_ground_truth.main([*base_arguments, "--gate", str(strict_gates)]) == 1
    captured = capsys.readouterr()
    assert "| soy | conab |" in captured.out
    assert "GATE FAILED" in captured.err

    assert score_ground_truth.main([*base_arguments, "--gate", str(passing_gates)]) == 0
    assert score_ground_truth.main([*base_arguments, "--gate", "missing-gates.json"]) == 0

    json_files = list((tmp_path / "scorecards").glob("*-synthetic.json"))
    markdown_files = list((tmp_path / "scorecards").glob("*-synthetic.md"))
    assert len(json_files) == 1
    assert len(markdown_files) == 1
    written = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert written["label"] == "synthetic"
    assert written["holdouts"]["example-run"]["area_weighted"] == {"overall_accuracy": 0.75}
