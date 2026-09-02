#!/usr/bin/env python3
"""Score national model outputs against the repository's official benchmark series."""

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

MODEL_SERIES = {
    "soy": (
        "Soybean",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
        "Soy_Sorghum",
    ),
    "sugarcane": ("Sugarcane",),
    "rice": ("Rice",),
    "coffee": ("Coffee",),
    "cotton": ("Cotton",),
    "forest": ("Forest",),
    "pasture": ("Pasture",),
    "cropland": (
        "Soybean",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
        "Soy_Sorghum",
        "Sugarcane",
        "Rice",
        "Coffee",
        "Cotton",
    ),
}

COMPARISONS = [
    ("soy", "conab", ("soy", "BR"), "CONAB planted"),
    ("soy", "mapbiomas", ("Soybean", "BR"), "MapBiomas soybean"),
    ("sugarcane", "conab", ("sugarcane", "BR"), "CONAB harvested"),
    ("sugarcane", "mapbiomas", ("Sugarcane", "BR"), "MapBiomas sugarcane"),
    ("rice", "conab", ("rice", "BR"), "CONAB all rice"),
    ("rice", "mapbiomas", ("Rice", "BR"), "MapBiomas rice"),
    ("coffee", "conab", ("coffee", "BR"), "CONAB in production"),
    ("cotton", "conab", ("cotton", "BR"), "CONAB planted"),
    ("forest", "mapbiomas", ("Forest", "BR"), "MapBiomas forest formation"),
    ("pasture", "mapbiomas", ("Pasture", "BR"), "MapBiomas pasture"),
    ("cropland", "mapbiomas", ("Agriculture", "BR"), "MapBiomas agriculture"),
]


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def load_model_series(year_sweep_dir: Path) -> dict[str, dict[int, float]]:
    """Load crop-year-end national class areas, including soy rotation classes."""
    result = {series_name: {} for series_name in MODEL_SERIES}
    for year_dir in sorted(year_sweep_dir.iterdir()):
        if not year_dir.is_dir() or len(year_dir.name) != 4 or not year_dir.name.isdigit():
            continue
        legend_path = year_dir / f"national_legend_{year_dir.name}.json"
        if not legend_path.is_file():
            continue

        stats = _load_json(legend_path)["stats"]
        year = int(year_dir.name)
        for series_name, class_names in MODEL_SERIES.items():
            result[series_name][year] = sum(
                float(stats.get(class_name, {}).get("km2", 0.0)) for class_name in class_names
            )
    return result


def load_counter_annual(counter_json: Path, convention: str) -> dict[int, float]:
    """Return annual counter increments using December or July year-end boundaries.

    ``calendar`` means Dec(y) - Dec(y-1), while ``prodes`` means Jul(y) - Jul(y-1).
    Years lacking either exact boundary are omitted rather than treated as partial years.
    """
    boundary_months = {"calendar": 12, "prodes": 7}
    if convention not in boundary_months:
        raise ValueError(f"unknown counter convention: {convention!r}")

    boundary_month = boundary_months[convention]
    values = _load_json(counter_json)["values"]
    endpoints = {
        int(month[:4]): float(value)
        for month, value in values.items()
        if int(month[5:]) == boundary_month
    }
    return {
        year: endpoints[year] - endpoints[year - 1]
        for year in sorted(endpoints)
        if year - 1 in endpoints
    }


def prodes_annual(prodes: dict, split_biennial: bool = True) -> dict[int, float]:
    """Return Amazon plus Cerrado national increments keyed by PRODES end year.

    When requested, Cerrado totals through ``cerrado_biennial_until`` are divided evenly
    between the stored even end year and its preceding year.
    """
    amazon = {int(year): float(value) for year, value in prodes["series"]["amazon"]["BR"].items()}
    cerrado = {int(year): float(value) for year, value in prodes["series"]["cerrado"]["BR"].items()}
    if split_biennial:
        cutoff = int(prodes["cerrado_biennial_until"])
        split_cerrado: dict[int, float] = {}
        for year, value in cerrado.items():
            if year <= cutoff:
                split_cerrado[year - 1] = split_cerrado.get(year - 1, 0.0) + value / 2
                split_cerrado[year] = split_cerrado.get(year, 0.0) + value / 2
            else:
                split_cerrado[year] = split_cerrado.get(year, 0.0) + value
        cerrado = split_cerrado

    return {
        year: amazon.get(year, 0.0) + cerrado.get(year, 0.0)
        for year in sorted(amazon.keys() | cerrado.keys())
    }


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the Pearson product-moment correlation for two equal-length sequences."""
    if len(a) != len(b):
        raise ValueError("Pearson inputs must have equal lengths")
    if len(a) < 2:
        raise ValueError("Pearson correlation needs at least two observations")

    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    left -= left.mean()
    right -= right.mean()
    denominator = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
    if denominator == 0:
        return float("nan")
    return float(np.dot(left, right) / denominator)


def compare(model: dict[int, float], reference: dict[int, float]) -> dict:
    """Compare model and reference levels over their overlapping years."""
    years = sorted(model.keys() & reference.keys())
    model_values = [float(model[year]) for year in years]
    reference_values = [float(reference[year]) for year in years]
    ratios = [
        model_value / reference_value
        for model_value, reference_value in zip(model_values, reference_values, strict=True)
    ]
    correlation = pearson(model_values, reference_values) if len(years) >= 3 else None
    if correlation is not None and not math.isfinite(correlation):
        correlation = None
    return {
        "years": years,
        "n": len(years),
        "r": correlation,
        "level_ratio_mean": float(np.mean(ratios)) if ratios else None,
        "level_ratio_median": float(np.median(ratios)) if ratios else None,
        "model_total": float(sum(model_values)),
        "reference_total": float(sum(reference_values)),
    }


def _benchmark_series(benchmark: dict, path: tuple[str, str]) -> dict[int, float] | None:
    """Return the benchmark series at ``path``, or None when the file does not carry it."""
    values = benchmark["series"].get(path[0], {}).get(path[1])
    if values is None:
        return None
    return {int(year): float(value) for year, value in values.items()}


def _verdict(correlation: float | None) -> str:
    """Classify only by correlation: strong >= .90, partial >= .75, otherwise weak."""
    if correlation is not None and correlation >= 0.9:
        return "strong"
    if correlation is not None and correlation >= 0.75:
        return "partial"
    return "weak"


def _load_holdouts(root: Path) -> dict[str, dict]:
    holdouts = {}
    for accuracy_path in sorted(root.glob("output/*/validation/accuracy.json")):
        accuracy = _load_json(accuracy_path)
        selected = {
            key: accuracy[key] for key in ("overall_accuracy", "kappa", "n_points", "points_csv")
        }
        if "area_weighted" in accuracy:
            selected["area_weighted"] = accuracy["area_weighted"]
        holdouts[accuracy_path.parents[1].name] = selected
    return holdouts


def _counter_total(counter_json: Path) -> float:
    values = _load_json(counter_json)["values"]
    latest_month = max(values)
    return float(values[latest_month])


def _drought_excess(calendar_annual: dict[int, float], year: int) -> float:
    neighbours = [
        calendar_annual[neighbour]
        for neighbour in (year - 2, year - 1, year + 1, year + 2)
        if neighbour in calendar_annual
    ]
    return float(calendar_annual[year] / np.mean(neighbours))


def build_scorecard(root: Path) -> dict:
    """Build the complete JSON-serializable ground-truth scorecard."""
    model = load_model_series(root / "output" / "year-sweep")
    benchmarks = {
        "conab": _load_json(root / "benchmarks" / "conab_state_series.json"),
        "mapbiomas": _load_json(root / "benchmarks" / "mapbiomas_state_series.json"),
    }

    crops = {}
    for series_name, benchmark_name, benchmark_path, label in COMPARISONS:
        reference = _benchmark_series(benchmarks[benchmark_name], benchmark_path)
        if reference is None:
            continue
        result = compare(model[series_name], reference)
        result["label"] = label
        result["verdict"] = _verdict(result["r"])
        crops[f"{series_name}|{benchmark_name}"] = result

    counter_path = root / "data" / "timelapse" / "counter.json"
    calendar_annual = load_counter_annual(counter_path, "calendar")
    prodes_counter_annual = load_counter_annual(counter_path, "prodes")
    official_prodes = prodes_annual(
        _load_json(root / "benchmarks" / "prodes_annual.json"), split_biennial=True
    )
    total_years = sorted(calendar_annual.keys() & official_prodes.keys())
    counter_total_for_years = sum(calendar_annual[year] for year in total_years)
    prodes_total_for_years = sum(official_prodes[year] for year in total_years)

    counter = {
        "total_km2": _counter_total(counter_path),
        "total_vs_prodes": float(counter_total_for_years / prodes_total_for_years),
        "annual_r": {
            "calendar": compare(calendar_annual, official_prodes)["r"],
            "prodes": compare(prodes_counter_annual, official_prodes)["r"],
        },
        "drought_excess": {
            str(year): _drought_excess(calendar_annual, year) for year in (2016, 2025)
        },
        "top3_years": [
            [year, increment]
            for year, increment in sorted(
                calendar_annual.items(), key=lambda item: item[1], reverse=True
            )[:3]
        ],
    }
    return {
        "generated_on": datetime.now(tz=UTC).date().isoformat(),
        "label": _git_label(root),
        "crops": crops,
        "counter": counter,
        "holdouts": _load_holdouts(root),
    }


_CROP_GATE_CHECKS = {"r_min", "level_ratio_mean_min", "level_ratio_mean_max"}
_COUNTER_GATE_CHECKS = {
    "total_vs_prodes_min",
    "total_vs_prodes_max",
    "annual_r_prodes_min",
    "drought_excess_max",
}


def _reject_unknown_keys(mapping: dict, allowed: set[str], location: str) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        keys = ", ".join(repr(key) for key in sorted(unknown))
        raise ValueError(f"unrecognized gate key at {location}: {keys}")


def _minimum_failure(name: str, value: float | None, minimum: float) -> str | None:
    if value is None:
        return f"{name} is unavailable (minimum {minimum:g})"
    if value < minimum:
        return f"{name} {value:.6f} is below minimum {minimum:g}"
    return None


def _maximum_failure(name: str, value: float | None, maximum: float) -> str | None:
    if value is None:
        return f"{name} is unavailable (maximum {maximum:g})"
    if value > maximum:
        return f"{name} {value:.6f} exceeds maximum {maximum:g}"
    return None


def check_gates(scorecard: dict, gates: dict) -> list[str]:
    """Return human-readable failures after validating and applying scorecard gates."""
    _reject_unknown_keys(gates, {"crops", "counter"}, "top level")
    failures = []

    crop_gates = gates.get("crops", {})
    for crop_key, gate in crop_gates.items():
        if crop_key not in scorecard["crops"]:
            raise ValueError(f"unrecognized crop gate key: {crop_key!r}")
        _reject_unknown_keys(gate, _CROP_GATE_CHECKS, f"crops.{crop_key}")
        result = scorecard["crops"][crop_key]
        for gate_key, threshold in gate.items():
            metric, direction = gate_key.rsplit("_", 1)
            if direction == "min":
                failure = _minimum_failure(f"{crop_key} {metric}", result[metric], float(threshold))
            else:
                failure = _maximum_failure(f"{crop_key} {metric}", result[metric], float(threshold))
            if failure:
                failures.append(failure)

    counter_gates = gates.get("counter", {})
    _reject_unknown_keys(counter_gates, _COUNTER_GATE_CHECKS, "counter")
    counter = scorecard["counter"]
    for gate_key, threshold_value in counter_gates.items():
        threshold = float(threshold_value)
        if gate_key == "annual_r_prodes_min":
            failure = _minimum_failure(
                "counter annual_r.prodes", counter["annual_r"]["prodes"], threshold
            )
            if failure:
                failures.append(failure)
        elif gate_key == "drought_excess_max":
            for year, value in counter["drought_excess"].items():
                failure = _maximum_failure(f"counter drought_excess.{year}", value, threshold)
                if failure:
                    failures.append(failure)
        else:
            metric, direction = gate_key.rsplit("_", 1)
            if direction == "min":
                failure = _minimum_failure(f"counter {metric}", counter[metric], threshold)
            else:
                failure = _maximum_failure(f"counter {metric}", counter[metric], threshold)
            if failure:
                failures.append(failure)
    return failures


def _format_number(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _render_markdown(scorecard: dict) -> str:
    lines = [
        "# Ground Truth Scorecard",
        "",
        f"Generated: {scorecard['generated_on']}  ",
        f"Label: {scorecard['label']}",
        "",
        "| Series | Benchmark | Reference | Years | n | r | Mean ratio | Median ratio | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for key, result in scorecard["crops"].items():
        series_name, benchmark_name = key.split("|", 1)
        years = result["years"]
        year_range = f"{years[0]}–{years[-1]}" if years else "—"
        lines.append(
            f"| {series_name} | {benchmark_name} | {result['label']} | {year_range} | "
            f"{result['n']} | {_format_number(result['r'])} | "
            f"{_format_number(result['level_ratio_mean'])} | "
            f"{_format_number(result['level_ratio_median'])} | {result['verdict']} |"
        )

    counter = scorecard["counter"]
    top_years = ", ".join(
        f"{year} ({increment:,.1f} km²)" for year, increment in counter["top3_years"]
    )
    lines.extend(
        [
            "",
            "## Loss counter",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Cumulative total | {counter['total_km2']:,.1f} km² |",
            f"| Total / PRODES over common calendar years | {counter['total_vs_prodes']:.3f} |",
            f"| Annual r (calendar) | {_format_number(counter['annual_r']['calendar'])} |",
            f"| Annual r (PRODES Aug–Jul) | {_format_number(counter['annual_r']['prodes'])} |",
            f"| Drought excess 2016 | {counter['drought_excess']['2016']:.3f} |",
            f"| Drought excess 2025 | {counter['drought_excess']['2025']:.3f} |",
            f"| Top 3 calendar years | {top_years} |",
            "",
            f"Holdout runs: {len(scorecard['holdouts'])}",
        ]
    )
    return "\n".join(lines) + "\n"


def _git_label(root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "nogit"
    return completed.stdout.strip() or "nogit"


def _rooted(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--label")
    parser.add_argument("--out", type=Path, default=Path("output/scorecard"))
    parser.add_argument("--gate", type=Path, default=Path("benchmarks/scorecard_gates.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write and print a scorecard, returning 1 only when a configured gate fails."""
    args = _build_parser().parse_args(argv)
    root = args.root.resolve()
    scorecard = build_scorecard(root)
    scorecard["label"] = args.label or scorecard["label"]
    markdown = _render_markdown(scorecard)

    output_dir = _rooted(root, args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{scorecard['generated_on']}-{scorecard['label']}"
    (output_dir / f"{filename}.json").write_text(
        json.dumps(scorecard, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"{filename}.md").write_text(markdown, encoding="utf-8")
    print(markdown, end="")

    gate_path = _rooted(root, args.gate)
    failures = check_gates(scorecard, _load_json(gate_path)) if gate_path.is_file() else []
    for failure in failures:
        print(f"GATE FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
