import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from agro_predictor import config, mapbiomas
from agro_predictor.geo import MODIS_PIXEL_SIZE_M, grid_cells
from agro_predictor.runs import LegendEntry

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_map_holdout.py"
SPEC = importlib.util.spec_from_file_location("make_map_holdout", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
make_map_holdout = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = make_map_holdout
SPEC.loader.exec_module(make_map_holdout)

draw_map_stratified_points = make_map_holdout.draw_map_stratified_points
label_from_mapbiomas = make_map_holdout.label_from_mapbiomas
main = make_map_holdout.main

RASTER_CRS = CRS.from_proj4("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")


def _write_raster(
    path: Path,
    data: np.ndarray,
    *,
    crs: CRS | str,
    transform,
    nodata: int = 255,
) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as destination:
        destination.write(data, 1)


def _legend() -> list[LegendEntry]:
    return [
        LegendEntry(1, "Forest", "Forest", "#006400"),
        LegendEntry(2, "Pasture", "Pasture", "#ffd966"),
        LegendEntry(3, "Soybean", "Soybean", "#e6b800"),
    ]


def test_draw_map_stratified_points_excludes_cells_and_is_deterministic(tmp_path):
    data = np.empty((24, 24), dtype=np.uint8)
    data[:, :8] = 1
    data[:, 8:16] = 2
    data[:, 16:23] = 3
    data[:, 23] = 255
    class_tif = tmp_path / "classes.tif"
    transform = from_origin(
        -3 * MODIS_PIXEL_SIZE_M,
        12 * MODIS_PIXEL_SIZE_M,
        MODIS_PIXEL_SIZE_M,
        MODIS_PIXEL_SIZE_M,
    )
    _write_raster(class_tif, data, crs=RASTER_CRS, transform=transform)

    baseline = draw_map_stratified_points(
        class_tif,
        _legend(),
        per_class=5,
        seed=42,
        excluded_cells=set(),
        oversample=4,
    )
    excluded_col, excluded_row = grid_cells(
        baseline.loc[[0], "longitude"].to_numpy(),
        baseline.loc[[0], "latitude"].to_numpy(),
        0.5,
    )
    excluded = {(int(excluded_col[0]), int(excluded_row[0]))}

    first = draw_map_stratified_points(
        class_tif,
        _legend(),
        per_class=5,
        seed=42,
        excluded_cells=excluded,
        oversample=4,
    )
    second = draw_map_stratified_points(
        class_tif,
        _legend(),
        per_class=5,
        seed=42,
        excluded_cells=excluded,
        oversample=4,
    )

    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {"longitude", "latitude", "map_label", "row", "col"}
    assert (first["map_label"].value_counts() <= 5).all()
    cell_cols, cell_rows = grid_cells(
        first["longitude"].to_numpy(), first["latitude"].to_numpy(), 0.5
    )
    sampled_cells = set(zip(cell_cols.tolist(), cell_rows.tolist(), strict=True))
    assert sampled_cells.isdisjoint(excluded)


def test_label_from_mapbiomas_keeps_pure_and_above_threshold_blocks(tmp_path):
    pixel_size = 0.00027
    transform = from_origin(-60.0, -19.0, pixel_size, pixel_size)
    data = np.full((12, 40), 250, dtype=np.uint8)
    data[0:8, 0:8] = 3
    data[0:5, 10:18] = 39
    data[5:8, 10:18] = 12
    data[0:4, 20:28] = 3
    data[4:8, 20:28] = 12
    mapbiomas_tif = tmp_path / "mapbiomas.tif"
    _write_raster(
        mapbiomas_tif,
        data,
        crs="EPSG:4326",
        transform=transform,
        nodata=255,
    )

    point_names = ["pure", "mixed", "below_threshold", "unmapped"]
    point_columns = [4, 14, 24, 34]
    coordinates = [rasterio.transform.xy(transform, 4, col) for col in point_columns]
    points = pd.DataFrame(
        {
            "longitude": [coordinate[0] for coordinate in coordinates],
            "latitude": [coordinate[1] for coordinate in coordinates],
            "start_date": "2023-09-14",
            "end_date": "2024-08-31",
            "map_label": point_names,
        }
    )
    original = points.copy(deep=True)

    labeled = label_from_mapbiomas(
        points,
        "MS",
        2024,
        mapbiomas_open=lambda _url: rasterio.open(mapbiomas_tif),
    )

    pd.testing.assert_frame_equal(points, original)
    assert labeled["map_label"].tolist() == ["pure", "mixed"]
    pure, mixed = labeled.itertuples(index=False)
    assert pure.label == "Forest"
    assert pure.purity == pytest.approx(1.0)
    assert pure.mapbiomas_code == 3
    assert mixed.label == "Soybean"
    assert mixed.purity == pytest.approx(0.625)
    assert mixed.mapbiomas_code == 39


def test_main_writes_mapstrat_sits_csv(tmp_path, monkeypatch):
    output_root = tmp_path / "output"
    labels_dir = tmp_path / "labels"
    run_name = "tiny-run"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True)
    labels_dir.mkdir()
    start_date = "2023-09-14"
    end_date = "2024-08-31"
    (run_dir / "run_labels.json").write_text(
        json.dumps(
            {
                "labels": ["Forest", "Pasture", "Soybean"],
                "version": "v1",
                "start_date": start_date,
                "end_date": end_date,
                "bands": ["NDVI", "EVI"],
            }
        ),
        encoding="utf-8",
    )

    class_data = np.array(
        [
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
            [1, 1, 2, 2, 3, 3],
        ],
        dtype=np.uint8,
    )
    class_transform = from_origin(-55.01, -19.99, 0.002, 0.002)
    _write_raster(
        run_dir / f"{run_name}_class_mosaic_clipped.tif",
        class_data,
        crs="EPSG:4326",
        transform=class_transform,
    )

    mapbiomas_path_template = tmp_path / "mapbiomas_{year}.tif"
    mapbiomas_data = np.full((128, 128), 3, dtype=np.uint8)
    _write_raster(
        Path(str(mapbiomas_path_template).format(year=2024)),
        mapbiomas_data,
        crs="EPSG:4326",
        transform=from_origin(-55.02, -19.98, 0.00027, 0.00027),
    )
    monkeypatch.setattr(config, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(config, "LABELS_DIR", labels_dir)
    monkeypatch.setattr(mapbiomas, "MAPBIOMAS_URL", str(mapbiomas_path_template))

    return_code = main(["--run", run_name, "--state", "ms", "--per-class", "2", "--seed", "7"])

    output_path = labels_dir / f"mapstrat_{run_name}.csv"
    assert return_code == 0
    assert output_path.exists()
    output = pd.read_csv(output_path)
    assert output.columns.tolist() == [
        "longitude",
        "latitude",
        "start_date",
        "end_date",
        "label",
        "map_label",
        "purity",
        "mapbiomas_code",
    ]
    assert len(output) > 0
    assert output["start_date"].eq(start_date).all()
    assert output["end_date"].eq(end_date).all()
