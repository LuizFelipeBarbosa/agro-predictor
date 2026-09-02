import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin, xy
from rasterio.warp import transform

from agro_predictor import validation

PIXEL_SIZE = 231.65635826
RASTER_CRS = CRS.from_proj4("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
TRANSFORM = from_origin(-5_000_000, -2_000_000, PIXEL_SIZE, PIXEL_SIZE)
RASTER_DATA = np.array([[1, 2], [255, 1]], dtype=np.uint8)


def _write_raster(path: Path) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=RASTER_DATA.shape[0],
        width=RASTER_DATA.shape[1],
        count=1,
        dtype="uint8",
        crs=RASTER_CRS,
        transform=TRANSFORM,
        nodata=255,
    ) as dest:
        dest.write(RASTER_DATA, 1)
    return path


def _legend() -> list[dict]:
    return [
        {"code": 1, "name": "Cerrado", "display": "Cerrado", "color": "#a1d99b"},
        {"code": 2, "name": "Pasture", "display": "Pasture", "color": "#fee391"},
    ]


def _point_for_cell(row: int, column: int) -> tuple[float, float]:
    x, y = xy(TRANSFORM, row, column, offset="center")
    longitudes, latitudes = transform(RASTER_CRS, "EPSG:4326", [x], [y])
    return longitudes[0], latitudes[0]


def _outside_point() -> tuple[float, float]:
    x = TRANSFORM.c - PIXEL_SIZE
    y = TRANSFORM.f - PIXEL_SIZE / 2
    longitudes, latitudes = transform(RASTER_CRS, "EPSG:4326", [x], [y])
    return longitudes[0], latitudes[0]


def _old_sample_class_at_points(
    class_tif: Path,
    points_df: pd.DataFrame,
    legend: list[dict],
) -> pd.DataFrame:
    """Old implementation kept for comparison only."""
    code_to_name = {int(entry["code"]): entry["name"] for entry in legend}
    predicted_labels = []

    with rasterio.open(class_tif) as src:
        xs, ys = transform(
            "EPSG:4326",
            src.crs,
            points_df["longitude"].tolist(),
            points_df["latitude"].tolist(),
        )
        nodata = src.nodata if src.nodata is not None else 255
        for x, y in zip(xs, ys, strict=True):
            if not (
                src.bounds.left <= x <= src.bounds.right
                and src.bounds.bottom <= y <= src.bounds.top
            ):
                predicted_labels.append(pd.NA)
                continue

            code = int(next(src.sample([(x, y)]))[0])
            if code == nodata:
                predicted_labels.append(pd.NA)
            else:
                predicted_labels.append(code_to_name.get(code, pd.NA))

    sampled = points_df.copy()
    sampled["predicted_label"] = predicted_labels
    return sampled


def test_sample_class_at_points_maps_codes_and_marks_unsampled(tmp_path):
    raster = _write_raster(tmp_path / "classes.tif")
    points = pd.DataFrame(
        [
            (*_point_for_cell(0, 0), "Cerrado"),
            (*_point_for_cell(0, 1), "Pasture"),
            (*_point_for_cell(1, 0), "Pasture"),
            (*_outside_point(), "Cerrado"),
        ],
        columns=["longitude", "latitude", "label"],
    )

    sampled = validation.sample_class_at_points(raster, points, _legend())

    assert sampled.loc[:1, "predicted_label"].tolist() == ["Cerrado", "Pasture"]
    assert pd.isna(sampled.loc[2, "predicted_label"])
    assert pd.isna(sampled.loc[3, "predicted_label"])
    assert "predicted_label" not in points.columns
    assert sampled.columns.tolist() == [*points.columns, "predicted_label"]


def test_sample_class_at_points_matches_old_edge_semantics(tmp_path):
    raster = tmp_path / "edge-classes.tif"
    edge_transform = from_origin(0, 2, 1, 1)
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=edge_transform,
        nodata=255,
    ) as dest:
        dest.write(RASTER_DATA, 1)

    points = pd.DataFrame(
        {
            "longitude": [2.0, 0.5, 0.0, 0.5, -1.0],
            "latitude": [1.5, 0.0, 2.0, 0.5, 1.0],
            "case": ["right edge", "bottom edge", "left/top edge", "nodata", "outside"],
        }
    )

    expected = _old_sample_class_at_points(raster, points, _legend())
    actual = validation.sample_class_at_points(raster, points, _legend())

    pd.testing.assert_frame_equal(actual, expected)
    assert actual["predicted_label"].tolist()[:3] == [pd.NA, pd.NA, "Cerrado"]
    assert actual["predicted_label"].isna().tolist() == [True, True, False, True, True]


def test_confusion_matrix_is_square_and_excludes_unsampled_rows():
    frame = pd.DataFrame(
        {
            "label": ["A", "A", "B", "B", "C"],
            "predicted_label": ["A", "B", "B", pd.NA, "A"],
        }
    )

    result = validation.confusion_matrix(frame)

    expected = pd.DataFrame(
        [[1, 1, 0], [0, 1, 0], [1, 0, 0]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
        dtype=int,
    )
    expected.index.name = "reference"
    pd.testing.assert_frame_equal(result, expected)
    assert result.index.name == "reference"
    assert result.columns.name is None
    assert int(frame["predicted_label"].isna().sum()) == 1


def test_confusion_matrix_zero_fills_reference_only_and_predicted_only_classes():
    frame = pd.DataFrame(
        {
            "label": ["A", "C"],
            "predicted_label": ["A", "D"],
        }
    )

    result = validation.confusion_matrix(frame)

    expected = pd.DataFrame(
        [[1, 0, 0], [0, 0, 1], [0, 0, 0]],
        index=["A", "C", "D"],
        columns=["A", "C", "D"],
        dtype=int,
    )
    expected.index.name = "reference"
    pd.testing.assert_frame_equal(result, expected)
    assert result.index.name == "reference"
    assert result.columns.name is None


def test_accuracy_metrics_matches_hand_calculation():
    cm = pd.DataFrame([[4, 1], [2, 3]], index=["A", "B"], columns=["A", "B"])

    metrics = validation.accuracy_metrics(cm)

    # n=10, OA=(4+3)/10=.7; expected=(5*6 + 5*4)/100=.5; kappa=(.7-.5)/(1-.5)=.4.
    assert metrics["overall_accuracy"] == pytest.approx(0.7)
    assert metrics["kappa"] == pytest.approx(0.4)
    assert metrics["per_class"]["A"]["producer_accuracy"] == pytest.approx(4 / 5)
    assert metrics["per_class"]["A"]["user_accuracy"] == pytest.approx(4 / 6)
    assert metrics["per_class"]["B"]["producer_accuracy"] == pytest.approx(3 / 5)
    assert metrics["per_class"]["B"]["user_accuracy"] == pytest.approx(3 / 4)


def test_area_weighted_metrics_matches_hand_calculation():
    cm = pd.DataFrame(
        [[8, 1, 2], [1, 7, 3], [1, 2, 5]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    result = validation.area_weighted_metrics(cm, {"A": 0.5, "B": 0.3, "C": 0.2})

    # Column totals are 10. Diagonal p_ii values are .4, .21, .1, so OA=.71.
    # Row proportions are .47, .32, .21; UA values are .8, .7, .5.
    # SE^2=.5^2*.8*.2/9 + .3^2*.7*.3/9 + .2^2*.5*.5/9.
    assert result["overall_accuracy"] == pytest.approx(0.71)
    assert result["overall_accuracy_se"] == pytest.approx(
        math.sqrt(0.5**2 * 0.8 * 0.2 / 9 + 0.3**2 * 0.7 * 0.3 / 9 + 0.2**2 * 0.5 * 0.5 / 9)
    )
    assert result["producer_accuracy"]["A"] == pytest.approx(0.4 / 0.47)
    assert result["producer_accuracy"]["B"] == pytest.approx(0.21 / 0.32)
    assert result["producer_accuracy"]["C"] == pytest.approx(0.1 / 0.21)
    assert result["user_accuracy"]["A"] == pytest.approx(0.8)
    assert result["user_accuracy"]["B"] == pytest.approx(0.7)
    assert result["user_accuracy"]["C"] == pytest.approx(0.5)
    assert result["area_estimates"]["A"]["proportion"] == pytest.approx(0.47)
    assert result["area_estimates"]["B"]["proportion"] == pytest.approx(0.32)
    assert result["area_estimates"]["C"]["proportion"] == pytest.approx(0.21)


def test_area_weighted_metrics_emits_hand_calculated_area_and_accuracy_uncertainty():
    cm = pd.DataFrame(
        [[8, 1, 2], [1, 7, 3], [1, 2, 5]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    result = validation.area_weighted_metrics(
        cm,
        {"A": 0.5, "B": 0.3, "C": 0.2},
        mapped_total_km2=1_000,
    )

    # Olofsson et al. 2014 eq. 10 structure, with every column total equal to 10:
    # p_A=.5*.8+.3*.1+.2*.2=.47, and
    # SE(p_A)^2=.5^2*.8*.2/9 + .3^2*.1*.9/9 + .2^2*.2*.8/9.
    expected_a_proportion_se = math.sqrt(
        0.5**2 * 0.8 * 0.2 / 9 + 0.3**2 * 0.1 * 0.9 / 9 + 0.2**2 * 0.2 * 0.8 / 9
    )
    assert result["area_estimates"]["A"]["proportion"] == pytest.approx(0.47)
    assert result["area_estimates"]["A"]["proportion_se"] == pytest.approx(expected_a_proportion_se)
    assert result["area_estimates"]["A"]["km2"] == pytest.approx(470)
    assert result["area_estimates"]["A"]["km2_se"] == pytest.approx(
        expected_a_proportion_se * 1_000
    )
    assert result["area_estimates"]["A"]["ci95_km2"] == pytest.approx(
        1.96 * expected_a_proportion_se * 1_000
    )
    assert result["area_estimates"]["A"]["mapped_km2"] == pytest.approx(500)

    # Eq. 7 structure for A: P_A=.4/.47 and SE(U_A)^2=.8*.2/9. The second term
    # uses A's proportions in the other two map strata.
    producer_a = 0.4 / 0.47
    user_a_se = math.sqrt(0.8 * 0.2 / 9)
    other_strata_variance = 0.3**2 * 0.1 * 0.9 / 9 + 0.2**2 * 0.2 * 0.8 / 9
    expected_producer_a_se = (
        math.sqrt(
            0.5**2 * (1 - producer_a) ** 2 * user_a_se**2 + producer_a**2 * other_strata_variance
        )
        / 0.47
    )
    assert result["user_accuracy_se"]["A"] == pytest.approx(user_a_se)
    assert result["producer_accuracy_se"]["A"] == pytest.approx(expected_producer_a_se)


def test_area_weighted_metrics_excludes_classes_without_mapped_area():
    cm = pd.DataFrame(
        [[4, 1, 0], [1, 3, 0], [0, 1, 10]],
        index=["A", "B", "C"],
        columns=["A", "B", "C"],
    )

    result = validation.area_weighted_metrics(
        cm,
        {"A": 0.8, "B": 0.2, "D": 0.4},
    )

    # C's perfect 10/10 column is excluded: weighted OA=.8*(4/5)+.2*(3/5)=.76.
    assert result["overall_accuracy"] == pytest.approx(0.76)
    assert result["unweighted_classes"] == ["C"]
    assert result["weights"]["C"] == 0.0
    assert result["user_accuracy"]["C"] is None
    assert result["unassessed_classes"] == ["D"]


def test_area_weighted_metrics_skips_single_sample_column_in_se():
    cm = pd.DataFrame([[1, 1], [0, 3]], index=["A", "B"], columns=["A", "B"])

    result = validation.area_weighted_metrics(cm, {"A": 0.4, "B": 0.6})

    # A has n_.j=1 and contributes nothing; B contributes .6^2*.75*.25/(4-1).
    expected_se = math.sqrt(0.6**2 * 0.75 * 0.25 / 3)
    assert math.isfinite(result["overall_accuracy_se"])
    assert result["overall_accuracy_se"] >= 0
    assert result["overall_accuracy_se"] == pytest.approx(expected_se)


def test_validate_map_writes_all_artifacts(tmp_path):
    run_dir = tmp_path / "fake-run"
    run_dir.mkdir()
    _write_raster(run_dir / "fake-run_class_mosaic.tif")
    clipped_raster = _write_raster(run_dir / "fake-run_class_mosaic_clipped.tif")
    (run_dir / "run_labels.json").write_text(
        json.dumps({"version": "v1", "labels": ["Cerrado", "Pasture"]}),
        encoding="utf-8",
    )
    points_csv = tmp_path / "mapbiomas_reference.csv"
    pd.DataFrame(
        [
            (*_point_for_cell(0, 0), "Cerrado"),
            (*_point_for_cell(0, 1), "Cerrado"),
            (*_point_for_cell(1, 1), "Cerrado"),
            (*_point_for_cell(1, 0), "Pasture"),
        ],
        columns=["longitude", "latitude", "label"],
    ).to_csv(points_csv, index=False)

    metrics = validation.validate_map(run_dir, points_csv, state="MS")

    validation_dir = run_dir / "validation"
    assert (validation_dir / "points.csv").exists()
    assert (validation_dir / "confusion_matrix.csv").exists()
    accuracy_path = validation_dir / "accuracy.json"
    assert accuracy_path.exists()
    payload = json.loads(accuracy_path.read_text(encoding="utf-8"))
    assert set(payload) == {
        "overall_accuracy",
        "kappa",
        "per_class",
        "n_points",
        "n_unsampled",
        "points_csv",
        "state",
        "generated_on",
        "reference",
        "caveat",
        "sampled_raster",
        "design",
        "design_caveat",
    }
    assert payload["n_points"] == 4
    assert payload["n_unsampled"] == 1
    assert payload["reference"] == "mapbiomas-c10"
    assert payload["sampled_raster"] == str(clipped_raster)
    assert payload["design"] == "reference-balanced"
    assert "not design-consistent" in payload["design_caveat"]
    assert payload["overall_accuracy"] == pytest.approx(metrics["overall_accuracy"])


@pytest.mark.parametrize(
    ("filename", "expected_design", "has_caveat"),
    [
        ("mapstrat_holdout.csv", "map-stratified", False),
        ("holdout.csv", "reference-balanced", True),
    ],
)
def test_validate_map_infers_sampling_design(
    tmp_path,
    make_run_dir,
    filename,
    expected_design,
    has_caveat,
):
    run_dir = make_run_dir(
        name="design-run",
        labels=("Cerrado", "Pasture"),
        class_data=RASTER_DATA,
    )
    points_csv = tmp_path / filename
    pd.DataFrame(
        [(*_point_for_cell(0, 0), "Cerrado")],
        columns=["longitude", "latitude", "label"],
    ).to_csv(points_csv, index=False)

    validation.validate_map(run_dir, points_csv)

    payload = json.loads((run_dir / "validation" / "accuracy.json").read_text())
    assert payload["design"] == expected_design
    assert ("design_caveat" in payload) is has_caveat


def test_validate_map_adds_area_weighted_metrics_when_areas_exist(tmp_path):
    run_dir = tmp_path / "fake-run"
    run_dir.mkdir()
    _write_raster(run_dir / "fake-run_class_mosaic.tif")
    (run_dir / "run_labels.json").write_text(
        json.dumps({"version": "v1", "labels": ["Cerrado", "Pasture"]}),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {
                "code": 1,
                "name": "Cerrado",
                "display": "Cerrado",
                "color": "#a1d99b",
                "pct": 70.0,
            },
            {
                "code": 2,
                "name": "Pasture",
                "display": "Pasture",
                "color": "#fee391",
                "pct": 30.0,
            },
            {
                "code": pd.NA,
                "name": "Total",
                "display": "",
                "color": "",
                "km2": 123.0,
                "pct": 100.0,
            },
        ]
    ).to_csv(run_dir / "areas.csv", index=False)
    points_csv = tmp_path / "mapbiomas_reference.csv"
    pd.DataFrame(
        [
            (*_point_for_cell(0, 0), "Cerrado"),
            (*_point_for_cell(0, 1), "Cerrado"),
            (*_point_for_cell(1, 1), "Cerrado"),
            (*_point_for_cell(1, 0), "Pasture"),
        ],
        columns=["longitude", "latitude", "label"],
    ).to_csv(points_csv, index=False)

    validation.validate_map(run_dir, points_csv, state="MS")

    payload = json.loads((run_dir / "validation" / "accuracy.json").read_text(encoding="utf-8"))
    assert "area_weighted" in payload
    assert isinstance(payload["area_weighted"]["overall_accuracy"], float)
    assert payload["area_weighted"]["area_estimates"]["Cerrado"]["km2"] is not None
