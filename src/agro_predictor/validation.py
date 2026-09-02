"""R-free validation of classified maps against reference points."""

import json
import logging
from collections.abc import Hashable
from datetime import date
from pathlib import Path
from typing import SupportsFloat, cast

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from agro_predictor import areas, geo

log = logging.getLogger(__name__)


def sample_class_at_points(
    class_tif: Path,
    points_df: pd.DataFrame,
    legend: list[dict],
) -> pd.DataFrame:
    """Sample a classified raster's class at each point; NA where unsampled."""
    code_to_name = {int(entry["code"]): entry["name"] for entry in legend}

    with rasterio.open(class_tif) as src:
        xs, ys = transform(
            "EPSG:4326",
            src.crs,
            points_df["longitude"].tolist(),
            points_df["latitude"].tolist(),
        )
        nodata = src.nodata if src.nodata is not None else 255

    codes = geo.sample_raster_codes(class_tif, np.asarray(xs), np.asarray(ys), nodata=nodata)
    predicted_labels = [code_to_name.get(int(code), pd.NA) for code in codes]

    sampled = points_df.copy()
    sampled["predicted_label"] = predicted_labels
    return sampled


def confusion_matrix(
    df: pd.DataFrame,
    reference_col: str = "label",
    predicted_col: str = "predicted_label",
) -> pd.DataFrame:
    """Build a reference x predicted confusion matrix, excluding unsampled rows."""
    sampled = df.loc[df[predicted_col].notna(), [reference_col, predicted_col]]
    classes = sorted(set(sampled[reference_col]) | set(sampled[predicted_col]))
    matrix = pd.crosstab(sampled[reference_col], sampled[predicted_col]).reindex(
        index=classes,
        columns=classes,
        fill_value=0,
    )
    matrix.index.name = "reference"
    matrix.columns.name = None
    return matrix


def accuracy_metrics(cm: pd.DataFrame) -> dict:
    """Overall accuracy, Cohen's kappa, and per-class producer/user accuracy."""
    values = cm.to_numpy(dtype=float)
    n = float(values.sum())
    if n == 0:
        overall_accuracy = float("nan")
        expected_agreement = float("nan")
        kappa = float("nan")
    else:
        overall_accuracy = float(np.trace(values) / n)
        row_totals = values.sum(axis=1)
        col_totals = values.sum(axis=0)
        expected_agreement = float(np.dot(row_totals, col_totals) / n**2)
        kappa = (
            float("nan")
            if expected_agreement == 1
            else float((overall_accuracy - expected_agreement) / (1 - expected_agreement))
        )

    row_totals = values.sum(axis=1)
    col_totals = values.sum(axis=0)
    per_class = {}
    for position, class_name in enumerate(cm.index):
        correct = values[position, position]
        per_class[class_name] = {
            "producer_accuracy": (
                float(correct / row_totals[position]) if row_totals[position] else None
            ),
            "user_accuracy": (
                float(correct / col_totals[position]) if col_totals[position] else None
            ),
        }

    return {
        "overall_accuracy": overall_accuracy,
        "kappa": kappa,
        "per_class": per_class,
    }


def area_weighted_metrics(
    cm: pd.DataFrame,
    mapped_proportions: dict[str, float],
    mapped_total_km2: float | None = None,
) -> dict:
    """Calculate Olofsson et al. (2014) poststratified estimators."""
    column_classes = list(cm.columns)
    row_classes = list(cm.index)

    raw_weights = {}
    for class_name in column_classes:
        raw_weight = float(mapped_proportions.get(class_name, 0.0))
        raw_weights[class_name] = raw_weight if raw_weight > 0 else 0.0

    weight_total = sum(raw_weights.values())
    weights = {
        class_name: (float(raw_weights[class_name] / weight_total) if weight_total else 0.0)
        for class_name in column_classes
    }

    column_totals = cm.sum(axis=0).astype(float)
    proportions = pd.DataFrame(0.0, index=cm.index, columns=cm.columns)
    for class_name in column_classes:
        column_total = float(column_totals[class_name])
        if weights[class_name] > 0 and column_total > 0:
            proportions[class_name] = (
                cm[class_name].astype(float) * weights[class_name] / column_total
            )

    diagonal_proportions = {
        class_name: (
            float(cast(SupportsFloat, proportions.at[class_name, class_name]))
            if class_name in proportions.index
            else 0.0
        )
        for class_name in column_classes
    }
    overall_accuracy = float(sum(diagonal_proportions.values()))

    producer_accuracy = {}
    for class_name in row_classes:
        estimated_proportion = float(proportions.loc[class_name].sum())
        correct_proportion = (
            float(cast(SupportsFloat, proportions.at[class_name, class_name]))
            if class_name in proportions.columns
            else 0.0
        )
        producer_accuracy[class_name] = (
            float(correct_proportion / estimated_proportion) if estimated_proportion else None
        )

    user_accuracy: dict[Hashable, float | None] = {}
    for class_name in column_classes:
        if weights[class_name] == 0:
            user_accuracy[class_name] = None
            continue

        column_total = float(column_totals[class_name])
        correct = (
            float(cast(SupportsFloat, cm.at[class_name, class_name]))
            if class_name in cm.index
            else 0.0
        )
        user_accuracy[class_name] = float(correct / column_total) if column_total else None

    user_accuracy_se = {}
    for class_name in column_classes:
        column_total = float(column_totals[class_name])
        class_accuracy = user_accuracy[class_name]
        user_accuracy_se[class_name] = (
            float(np.sqrt(class_accuracy * (1 - class_accuracy) / (column_total - 1)))
            if class_accuracy is not None and column_total > 1
            else None
        )

    area_estimates = {}
    for class_name in row_classes:
        estimated_proportion = float(proportions.loc[class_name].sum())
        area_variance = 0.0
        for column_class in column_classes:
            column_total = float(column_totals[column_class])
            if weights[column_class] == 0 or column_total <= 1:
                continue
            class_fraction = (
                float(cast(SupportsFloat, cm.at[class_name, column_class])) / column_total
            )
            area_variance += (
                weights[column_class] ** 2
                * class_fraction
                * (1 - class_fraction)
                / (column_total - 1)
            )
        proportion_se = float(np.sqrt(area_variance))
        area_estimates[class_name] = {
            "proportion": estimated_proportion,
            "proportion_se": proportion_se,
            "km2": (
                float(estimated_proportion * mapped_total_km2)
                if mapped_total_km2 is not None
                else None
            ),
            "km2_se": (
                float(proportion_se * mapped_total_km2) if mapped_total_km2 is not None else None
            ),
            "ci95_km2": (
                float(1.96 * proportion_se * mapped_total_km2)
                if mapped_total_km2 is not None
                else None
            ),
            "mapped_km2": (
                float(weights.get(class_name, 0.0) * mapped_total_km2)
                if mapped_total_km2 is not None
                else None
            ),
        }

    producer_accuracy_se: dict[Hashable, float | None] = {}
    for class_name in row_classes:
        class_accuracy = producer_accuracy[class_name]
        estimated_proportion = cast(float, area_estimates[class_name]["proportion"])
        if class_accuracy is None or estimated_proportion == 0:
            producer_accuracy_se[class_name] = None
            continue

        class_weight = weights.get(class_name, 0.0)
        class_user_se = user_accuracy_se.get(class_name) or 0.0
        variance_numerator = class_weight**2 * (1 - class_accuracy) ** 2 * class_user_se**2
        other_classes_variance = 0.0
        for column_class in column_classes:
            column_total = float(column_totals[column_class])
            if column_class == class_name or weights[column_class] == 0 or column_total <= 1:
                continue
            class_fraction = (
                float(cast(SupportsFloat, cm.at[class_name, column_class])) / column_total
            )
            other_classes_variance += (
                weights[column_class] ** 2
                * class_fraction
                * (1 - class_fraction)
                / (column_total - 1)
            )
        variance_numerator += class_accuracy**2 * other_classes_variance
        producer_accuracy_se[class_name] = float(np.sqrt(variance_numerator) / estimated_proportion)

    variance = 0.0
    for class_name in column_classes:
        column_total = float(column_totals[class_name])
        class_accuracy = user_accuracy[class_name]
        if weights[class_name] == 0 or column_total <= 1 or class_accuracy is None:
            continue
        variance += (
            weights[class_name] ** 2 * class_accuracy * (1 - class_accuracy) / (column_total - 1)
        )

    return {
        "overall_accuracy": overall_accuracy,
        "overall_accuracy_se": float(np.sqrt(variance)),
        "producer_accuracy": producer_accuracy,
        "user_accuracy": user_accuracy,
        "weights": weights,
        "unweighted_classes": [
            class_name for class_name in column_classes if weights[class_name] == 0
        ],
        "unassessed_classes": [
            class_name
            for class_name, mapped_proportion in mapped_proportions.items()
            if mapped_proportion > 0 and class_name not in cm.columns
        ],
        "area_estimates": area_estimates,
        "user_accuracy_se": user_accuracy_se,
        "producer_accuracy_se": producer_accuracy_se,
    }


def validate_map(
    run_dir: Path,
    points_csv: Path,
    state: str | None = "MS",
) -> dict:
    """Validate a classified run against reference points; persist artifacts."""
    run_dir = Path(run_dir)
    points_csv = Path(points_csv)
    legend = areas.load_run_legend(run_dir)
    mosaic_tif = areas.find_or_build_mosaic(run_dir)
    clipped_tif = mosaic_tif.with_name(f"{mosaic_tif.stem}_clipped.tif")
    sampled_raster = clipped_tif if clipped_tif.exists() else mosaic_tif
    points_df = pd.read_csv(points_csv)
    sampled = sample_class_at_points(sampled_raster, points_df, legend)

    validation_dir = run_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(validation_dir / "points.csv", index=False)
    cm = confusion_matrix(sampled)
    cm.to_csv(validation_dir / "confusion_matrix.csv")

    metrics = accuracy_metrics(cm)
    areas_path = run_dir / "areas.csv"
    area_weighted = None
    if areas_path.exists():
        areas_df = pd.read_csv(areas_path)
        mapped_proportions = {
            row["name"]: float(row["pct"]) / 100
            for _, row in areas_df.loc[areas_df["code"].notna()].iterrows()
        }
        total_row = areas_df.loc[areas_df["code"].isna()]
        mapped_total_km2 = float(total_row["km2"].iloc[0])
        area_weighted = area_weighted_metrics(cm, mapped_proportions, mapped_total_km2)

    n_points = len(sampled)
    n_unsampled = int(sampled["predicted_label"].isna().sum())
    reference = "mapbiomas-c10" if points_csv.name.startswith("mapbiomas") else "user-labels"
    design = "map-stratified" if points_csv.name.startswith("mapstrat_") else "reference-balanced"
    payload = {
        **metrics,
        "n_points": n_points,
        "n_unsampled": n_unsampled,
        "points_csv": str(points_csv),
        "state": state,
        "generated_on": date.today().isoformat(),  # noqa: DTZ011
        "reference": reference,
        "caveat": (
            "reference labels are MapBiomas-derived weak labels, not field truth; "
            "independence holds only if the map was trained without these points"
        ),
        "sampled_raster": str(sampled_raster),
        "design": design,
    }
    if design == "reference-balanced":
        payload["design_caveat"] = (
            "reference sample is balanced per class and spatially split, not stratified by map "
            "class; the post-stratified estimates below treat map-class column totals as stratum "
            "sizes and are not design-consistent"
        )
    if area_weighted is not None:
        payload["area_weighted"] = area_weighted
    (validation_dir / "accuracy.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )

    log.info(f"Overall accuracy: {metrics['overall_accuracy']:.4f}")
    log.info(f"Kappa: {metrics['kappa']:.4f}")
    if area_weighted is not None:
        log.info(
            f"Area-weighted OA: {area_weighted['overall_accuracy']:.4f} "
            f"(SE {area_weighted['overall_accuracy_se']:.4f})"
        )
    else:
        log.warning("areas.csv not found; skipping area-weighted metrics")
    per_class = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
    per_class.index.name = "class"
    log.info(per_class.to_string())
    return metrics
