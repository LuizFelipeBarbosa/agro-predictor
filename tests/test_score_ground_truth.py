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


def _write_attribution_and_legacy_counters(root: Path) -> None:
    annual = {str(year): float(year - 2010) for year in range(2013, 2026)}
    _write_json(
        root / "data" / "timelapse" / "counter_attribution.json",
        {
            "label": "Attributed loss",
            "unit": "km2",
            "pixel_area_km2": 1.0,
            "masked": True,
            "by_month": {},
            "by_calendar_year": annual,
            "by_prodes_year": {year: value * 2 for year, value in annual.items()},
        },
    )
    _write_json(
        root / "data" / "timelapse" / "counter_legacy_unmasked.json",
        {
            "label": "Legacy loss",
            "unit": "km2",
            "values": {"2024-12": 7.0, "2025-01": 9.0},
        },
    )


def _write_state_area_run(root: Path) -> None:
    run_dir = root / "output" / "ms-2025-2026"
    _write_json(
        run_dir / "run_labels.json",
        {
            "labels": [
                "Soybean",
                "Soy_Corn",
                "Sugarcane",
                "Coffee",
                "Rice",
                "Pasture",
                "Forest",
            ],
            "version": "synthetic-v1",
            "start_date": "2025-08-01",
            "end_date": "2026-07-31",
        },
    )
    area_estimates = {
        "Soybean": {"km2": 100.0, "ci95_km2": 3.0, "mapped_km2": 90.0},
        "Soy_Corn": {"km2": 20.0, "ci95_km2": 4.0, "mapped_km2": 25.0},
        "Sugarcane": {"km2": 30.0, "ci95_km2": 2.0, "mapped_km2": 28.0},
        "Coffee": {"km2": 10.0, "ci95_km2": 1.0, "mapped_km2": 9.0},
        "Rice": {"km2": 12.0, "ci95_km2": 2.0, "mapped_km2": 11.0},
        "Pasture": {"km2": 60.0, "ci95_km2": 5.0, "mapped_km2": 55.0},
        "Forest": {"km2": 50.0, "ci95_km2": 10.0, "mapped_km2": 45.0},
    }
    _write_json(
        run_dir / "validation" / "accuracy.json",
        {
            "overall_accuracy": 0.8,
            "kappa": 0.7,
            "n_points": 50,
            "points_csv": "state-points.csv",
            "design": "map-stratified",
            "area_weighted": {
                "overall_accuracy": 0.75,
                "overall_accuracy_se": 0.02,
                "area_estimates": area_estimates,
            },
        },
    )

    conab_path = root / "benchmarks" / "conab_state_series.json"
    conab = json.loads(conab_path.read_text(encoding="utf-8"))
    conab["series"]["soy"]["MS"] = {"2026": 122.0}
    _write_json(conab_path, conab)

    mapbiomas_path = root / "benchmarks" / "mapbiomas_state_series.json"
    mapbiomas = json.loads(mapbiomas_path.read_text(encoding="utf-8"))
    mapbiomas["series"]["Soybean"]["MS"] = {"2024": 130.0}
    _write_json(mapbiomas_path, mapbiomas)


def test_load_model_series_sums_soy_rotations_and_ignores_non_year_entries(tmp_path):
    year_sweep = tmp_path / "year-sweep"
    _write_year_sweep(year_sweep)

    result = score_ground_truth.load_model_series(year_sweep)

    assert result["soy"] == {2023: 11.5, 2024: 23.0, 2025: 34.5}
    assert result["cropland"] == {2023: 21.5, 2024: 43.0, 2025: 64.5}
    assert 2026 not in result["forest"]


def test_other_crop_is_cropland_but_not_soy():
    assert "Other_Crop" in score_ground_truth.MODEL_SERIES["cropland"]
    assert "Other_Crop" not in score_ground_truth.MODEL_SERIES["soy"]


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


def test_build_scorecard_scores_attribution_and_legacy_counter(tmp_path):
    _write_synthetic_repo(tmp_path)
    _write_attribution_and_legacy_counters(tmp_path)

    scorecard = score_ground_truth.build_scorecard(tmp_path)
    attribution = scorecard["counter"]["attribution"]

    assert attribution["present"] is True
    assert attribution["annual_r_prodes"] == pytest.approx(1.0)
    assert attribution["annual_r_calendar"] == pytest.approx(1.0)
    assert attribution["drought_excess"] == {
        "2016": pytest.approx(1.0),
        "2025": pytest.approx(15.0 / 13.5),
    }
    assert attribution["top3_years"] == [[2025, 15.0], [2024, 14.0], [2023, 13.0]]
    assert scorecard["counter"]["masked"] is True
    assert scorecard["counter"]["legacy_total"] == 9.0

    passing = {
        "counter": {
            "attribution_annual_r_prodes_min": 0.99,
            "attribution_drought_excess_max": 1.2,
        }
    }
    assert score_ground_truth.check_gates(scorecard, passing) == []

    failures = score_ground_truth.check_gates(
        scorecard, {"counter": {"attribution_drought_excess_max": 1.05}}
    )
    assert len(failures) == 1
    assert "attribution.drought_excess.2025" in failures[0]


def test_build_scorecard_surfaces_state_area_estimates_and_gates(tmp_path):
    _write_synthetic_repo(tmp_path)
    _write_state_area_run(tmp_path)

    scorecard = score_ground_truth.build_scorecard(tmp_path)
    state_rows = [row for row in scorecard["state_areas"] if row["run"] == "ms-2025-2026"]

    assert [row["series"] for row in state_rows] == [
        "soy",
        "sugarcane",
        "coffee",
        "rice",
        "pasture",
        "forest",
    ]
    soy = state_rows[0]
    assert soy == {
        "run": "ms-2025-2026",
        "uf": "MS",
        "series": "soy",
        "crop_year_end": 2026,
        "mapbiomas_year": 2024,
        "estimated_km2": 120.0,
        "ci95_km2": 5.0,
        "mapped_km2": 115.0,
        "conab_km2": 122.0,
        "mapbiomas_km2": 130.0,
    }
    forest = state_rows[-1]
    assert forest["conab_km2"] is None
    assert forest["mapbiomas_km2"] is None
    assert scorecard["holdouts"]["ms-2025-2026"]["design"] == "map-stratified"
    assert scorecard["holdouts"]["ms-2025-2026"]["overall_accuracy_se"] == 0.02
    assert scorecard["holdouts"]["ms-2025-2026"]["area_estimates"]["Soybean"] == {
        "km2": 100.0,
        "ci95_km2": 3.0,
        "mapped_km2": 90.0,
    }
    assert "## State area cross-check" in score_ground_truth._render_markdown(scorecard)

    assert (
        score_ground_truth.check_gates(
            scorecard, {"state_areas": {"soy": {"ci_covers_reference_min_fraction": 0.0}}}
        )
        == []
    )
    failures = score_ground_truth.check_gates(
        scorecard, {"state_areas": {"soy": {"ci_covers_reference_min_fraction": 0.5}}}
    )
    assert len(failures) == 1
    assert "state_areas.soy ci_covers_reference_fraction" in failures[0]

    with pytest.raises(ValueError, match="mystery"):
        score_ground_truth.check_gates(
            scorecard,
            {"state_areas": {"mystery": {"ci_covers_reference_min_fraction": 0.5}}},
        )


def test_check_gates_ignores_metadata_notes():
    scorecard = _gate_scorecard()
    scorecard["state_areas"] = [
        {
            "series": "soy",
            "estimated_km2": 10.0,
            "ci95_km2": 1.0,
            "mapbiomas_km2": 10.5,
        }
    ]
    gates = {
        "_note": "top-level metadata",
        "counter": {"_note": "counter metadata", "total_vs_prodes_min": 1.0},
        "state_areas": {
            "_note": "section metadata",
            "soy": {
                "_note": "series metadata",
                "ci_covers_reference_min_fraction": 1.0,
            },
        },
    }

    assert score_ground_truth.check_gates(scorecard, gates) == []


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
    assert "## Executive summary" in captured.out
    assert "**Release gates:** FAIL" in captured.out
    assert "| soy | conab |" in captured.out
    assert "GATE FAILED" in captured.err

    assert score_ground_truth.main([*base_arguments, "--gate", str(passing_gates)]) == 0
    captured = capsys.readouterr()
    assert "**Release gates:** PASS" in captured.out
    assert score_ground_truth.main([*base_arguments, "--gate", "missing-gates.json"]) == 0

    json_files = list((tmp_path / "scorecards").glob("*-synthetic.json"))
    markdown_files = list((tmp_path / "scorecards").glob("*-synthetic.md"))
    assert len(json_files) == 1
    assert len(markdown_files) == 1
    written = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert written["label"] == "synthetic"
    assert written["holdouts"]["example-run"]["area_weighted"] == {"overall_accuracy": 0.75}
    assert written["holdouts"]["example-run"]["design"] is None
    assert written["holdouts"]["example-run"]["overall_accuracy_se"] is None
    assert "area_estimates" not in written["holdouts"]["example-run"]
    assert written["counter"]["attribution"] == {"present": False}
    assert written["counter"]["masked"] is None
    assert written["counter"]["legacy_total"] is None
    assert written["state_areas"] == []
    assert "## State area cross-check" not in markdown_files[0].read_text(encoding="utf-8")
