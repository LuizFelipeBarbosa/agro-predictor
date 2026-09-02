#!/usr/bin/env python3
"""Sweep vegetation-loss detector parameters against state-level PRODES totals."""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import date
from pathlib import Path

from agro_predictor import config
from agro_predictor.timelapse.counter import compute_counter
from agro_predictor.timelapse.grid import load_grid, state_mask, state_window

try:
    from agro_predictor.timelapse.counter import DetectorParams
except ImportError:

    @dataclass(frozen=True)
    class DetectorParams:
        """Temporary compatibility definition until counter.DetectorParams is available."""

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
            digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
            return f"detector-{digest}"

        @classmethod
        def from_json(cls, text: str) -> "DetectorParams":
            return cls(**json.loads(text))


REPO_ROOT = Path(__file__).resolve().parents[1]
PRODES_PATH = REPO_ROOT / "benchmarks" / "prodes_annual.json"
SCORE_SCRIPT_PATH = REPO_ROOT / "scripts" / "score_ground_truth.py"

SCORE_SPEC = importlib.util.spec_from_file_location("_sweep_score_ground_truth", SCORE_SCRIPT_PATH)
if SCORE_SPEC is None or SCORE_SPEC.loader is None:
    raise RuntimeError(f"Could not load scoring helpers from {SCORE_SCRIPT_PATH}")
_score_ground_truth = importlib.util.module_from_spec(SCORE_SPEC)
sys.modules[SCORE_SPEC.name] = _score_ground_truth
SCORE_SPEC.loader.exec_module(_score_ground_truth)
pearson = _score_ground_truth.pearson
_national_prodes_annual = _score_ground_truth.prodes_annual

SCORE_FIELDS = (
    "total_km2",
    "prodes_total_km2",
    "total_ratio",
    "r_detection_prodes_year",
    "r_attribution_prodes_year",
    "excess_2016",
    "excess_2025",
    "early_ratio",
    "top3_years",
)


def parameter_grid(spec: dict[str, list]) -> list[DetectorParams]:
    """Return the valid Cartesian product described by a parameter specification."""
    names = list(spec)
    combinations = []
    defaults = DetectorParams()
    for values in itertools.product(*(spec[name] for name in names)):
        arguments = dict(zip(names, values, strict=True))
        persistence_m = arguments.get("persistence_m", defaults.persistence_m)
        persistence_n = arguments.get("persistence_n", defaults.persistence_n)
        if persistence_m > persistence_n:
            continue
        combinations.append(DetectorParams(**arguments))
    return combinations


def prodes_state_annual(
    prodes: dict,
    uf: str,
    *,
    split_biennial: bool = True,
) -> dict[int, float]:
    """Return Amazon plus Cerrado PRODES increments for one state."""
    series = prodes["series"]
    normalized_uf = uf.upper()
    amazon = {
        int(year): float(value)
        for year, value in series.get("amazon", {}).get(normalized_uf, {}).items()
    }
    cerrado = {
        int(year): float(value)
        for year, value in series.get("cerrado", {}).get(normalized_uf, {}).items()
    }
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


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _calendar_year_increments(values: dict[str, float]) -> dict[int, float]:
    december = {
        int(month[:4]): float(value) for month, value in values.items() if month.endswith("-12")
    }
    return {
        year: december[year] - december[year - 1]
        for year in sorted(december)
        if year - 1 in december
    }


def _correlation(model: dict[int, float], reference: dict[int, float]) -> float:
    years = sorted(model.keys() & reference.keys())
    if len(years) < 2:
        return float("nan")
    return pearson(
        [model[year] for year in years],
        [reference[year] for year in years],
    )


def _neighbor_excess(series: dict[int, float], year: int) -> float:
    if year not in series:
        return float("nan")
    neighbors = [
        series[neighbor]
        for neighbor in (year - 2, year - 1, year + 1, year + 2)
        if neighbor in series
    ]
    if not neighbors:
        return float("nan")
    return series[year] - sum(neighbors) / len(neighbors)


def score_run(counter_json: Path, attribution_json: Path, prodes_uf: dict[int, float]) -> dict:
    """Score one detector replay against one state's annual PRODES series."""
    counter_values = _load_json(counter_json)["values"]
    attribution = {
        int(year): float(value)
        for year, value in _load_json(attribution_json)["by_prodes_year"].items()
    }

    total_km2 = max((float(value) for value in counter_values.values()), default=0.0)
    prodes_total_km2 = sum(prodes_uf.values())
    early_prodes = sum(prodes_uf.get(year, 0.0) for year in range(2001, 2005))
    top_years = sorted(attribution, key=lambda year: (-attribution[year], year))[:3]

    return {
        "total_km2": total_km2,
        "prodes_total_km2": prodes_total_km2,
        "total_ratio": (total_km2 / prodes_total_km2 if prodes_total_km2 else float("nan")),
        "r_detection_prodes_year": _correlation(
            _calendar_year_increments(counter_values), prodes_uf
        ),
        "r_attribution_prodes_year": _correlation(attribution, prodes_uf),
        "excess_2016": _neighbor_excess(attribution, 2016),
        "excess_2025": _neighbor_excess(attribution, 2025),
        "early_ratio": (
            sum(attribution.get(year, 0.0) for year in range(2001, 2005)) / early_prodes
            if early_prodes
            else float("nan")
        ),
        "top3_years": ",".join(str(year) for year in top_years),
    }


def _detector_field_names() -> list[str]:
    return [field.name for field in fields(DetectorParams)]


def _csv_field_names() -> list[str]:
    return ["uf", "detector_id", *_detector_field_names(), *SCORE_FIELDS, "seconds"]


def _ensure_csv(path: Path, field_names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        return
    with path.open("w", encoding="utf-8", newline="") as destination:
        csv.DictWriter(destination, fieldnames=field_names).writeheader()


def _existing_runs(path: Path) -> set[tuple[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        return {
            (row["uf"], row["detector_id"])
            for row in csv.DictReader(source)
            if row.get("uf") is not None and row.get("detector_id") is not None
        }


def _append_csv_row(path: Path, field_names: list[str], row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="") as destination:
        csv.DictWriter(destination, fieldnames=field_names).writerow(row)


def _markdown_value(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _write_markdown(csv_path: Path, markdown_path: Path, field_names: list[str]) -> None:
    with csv_path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    def sort_key(row: dict[str, str]) -> tuple[bool, float]:
        try:
            correlation = float(row["r_attribution_prodes_year"])
        except (KeyError, TypeError, ValueError):
            correlation = float("nan")
        return math.isnan(correlation), -correlation if not math.isnan(correlation) else 0.0

    rows.sort(key=sort_key)
    lines = [
        "| " + " | ".join(field_names) + " |",
        "| " + " | ".join("---" for _ in field_names) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_markdown_value(row.get(name, "")) for name in field_names) + " |"
        for row in rows
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sweep(
    ufs: list[str],
    grid: list[DetectorParams],
    *,
    months: list[str],
    out_dir: Path,
    strip_rows: int = 1024,
) -> Path:
    """Run and score each requested state/parameter combination."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sweep.csv"
    field_names = _csv_field_names()
    _ensure_csv(csv_path, field_names)
    completed = _existing_runs(csv_path)

    prodes = _load_json(PRODES_PATH)
    national_grid = load_grid()
    state_inputs = {}

    for requested_uf in ufs:
        uf = requested_uf.upper()
        prodes_uf = prodes_state_annual(prodes, uf)
        for params in grid:
            detector_id = params.detector_id()
            run_key = (uf, detector_id)
            if run_key in completed:
                continue

            if uf not in state_inputs:
                state_inputs[uf] = (
                    state_window(national_grid, uf),
                    state_mask(national_grid, uf),
                )
            window, land_mask = state_inputs[uf]

            started = time.perf_counter()
            outputs = compute_counter(
                months,
                national_grid,
                window=window,
                land_mask=land_mask,
                mask_to_brazil=True,
                strip_rows=strip_rows,
                output_dir=out_dir / uf / detector_id,
                resume=True,
                detector=params,
            )
            scores = score_run(outputs.counter_json, outputs.attribution_json, prodes_uf)
            seconds = time.perf_counter() - started

            row = {
                "uf": uf,
                "detector_id": detector_id,
                **asdict(params),
                **scores,
                "seconds": seconds,
            }
            _append_csv_row(csv_path, field_names, row)
            completed.add(run_key)
            print(
                f"{uf} {detector_id} "
                f"r_attribution_prodes_year={scores['r_attribution_prodes_year']:.6g} "
                f"total_ratio={scores['total_ratio']:.6g} "
                f"early_ratio={scores['early_ratio']:.6g}"
            )

    _write_markdown(csv_path, out_dir / "sweep.md", field_names)
    return csv_path


def _month_range(first: str, last: str) -> list[str]:
    def parse(value: str) -> date:
        try:
            parsed = date.fromisoformat(f"{value}-01")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid month {value!r}; expected YYYY-MM") from error
        if parsed.strftime("%Y-%m") != value:
            raise ValueError(f"Invalid month {value!r}; expected YYYY-MM")
        return parsed

    current = parse(first)
    end = parse(last)
    if current > end:
        raise ValueError(f"--from {first} must not be after --to {last}")

    result = []
    while current <= end:
        result.append(current.strftime("%Y-%m"))
        current = date(current.year + (current.month == 12), current.month % 12 + 1, 1)
    return result


def _parse_ufs(value: str) -> list[str]:
    ufs = [part.strip().upper() for part in value.split(",") if part.strip()]
    if not ufs:
        raise ValueError("--ufs must contain at least one UF code")
    invalid = sorted(set(ufs) - set(config.ALL_UFS))
    if invalid:
        raise ValueError(f"Invalid UF code(s): {', '.join(invalid)}")
    return ufs


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ufs", required=True, help="comma-separated UF codes")
    parser.add_argument("--grid", type=Path, required=True, help="detector parameter-grid JSON")
    parser.add_argument("--from", dest="from_month", required=True, help="first month, YYYY-MM")
    parser.add_argument("--to", dest="to_month", required=True, help="last month, YYYY-MM")
    parser.add_argument("--out", type=Path, required=True, help="sweep output directory")
    parser.add_argument("--strip-rows", type=int, default=1024)
    parser.add_argument("--baseline-only-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _argument_parser().parse_args(argv)
    if args.strip_rows <= 0:
        raise ValueError("--strip-rows must be positive")

    ufs = _parse_ufs(args.ufs)
    months = _month_range(args.from_month, args.to_month)
    parameter_spec = _load_json(args.grid)
    params_grid = parameter_grid(parameter_spec)

    if args.baseline_only_check:
        print(f"months={len(months)} parameter_combinations={len(params_grid)}")
        return 0

    csv_path = run_sweep(
        ufs,
        params_grid,
        months=months,
        out_dir=args.out,
        strip_rows=args.strip_rows,
    )
    print(csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
