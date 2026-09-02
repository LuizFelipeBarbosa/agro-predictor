import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from agro_predictor import config

PIXEL_SIZE = 231.65635826
RASTER_CRS = CRS.from_proj4("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
TRANSFORM = from_origin(-5_000_000, -2_000_000, PIXEL_SIZE, PIXEL_SIZE)
CLASS_DATA = np.array(
    [
        [1, 1, 2, 255],
        [1, 2, 2, 255],
        [3, 3, 2, 255],
        [3, 3, 3, 255],
    ],
    dtype=np.uint8,
)


@pytest.fixture(autouse=True)
def _isolated_labels_csv(request, monkeypatch, tmp_path):
    """Prevent tests from touching the repo's real data/labels/labels.csv."""
    if request.node.module.__name__ == "test_config":
        yield
        return
    monkeypatch.setattr(config, "LABELS_CSV_PATH", tmp_path / "labels.csv")
    yield


def _write_raster(path: Path, data: np.ndarray, *, nodata=None) -> None:
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
        crs=RASTER_CRS,
        transform=TRANSFORM,
        nodata=nodata,
    ) as destination:
        destination.write(data)


@pytest.fixture
def make_run_dir(tmp_path):
    def _make(
        name="test-run",
        *,
        short_form=False,
        tile="012010",
        start="2023-09-14",
        end="2024-08-28",
        version="v1",
        labels=("Cerrado", "Forest", "Pasture"),
        with_mosaic=True,
        class_data=None,
        probability_data=None,
        probability_nodata=None,
        probability_kind="bayes",
    ) -> Path:
        run_dir = tmp_path / name
        run_dir.mkdir()

        if class_data is None:
            class_data = CLASS_DATA

        metadata = {"labels": list(labels), "version": version}
        if not short_form:
            metadata |= {
                "start_date": start,
                "end_date": end,
                "bands": ["NDVI", "EVI"],
                "num_trees": 100,
                "mtry": None,
                "rebalance": None,
            }
        (run_dir / "run_labels.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

        filename_prefix = f"TERRA_MODIS_{tile}_{start}_{end}"
        _write_raster(
            run_dir / f"{filename_prefix}_class_{version}.tif",
            class_data,
            nodata=255,
        )
        if probability_data is None:
            probability_data = np.linspace(
                0.05,
                0.95,
                num=len(labels) * class_data.size,
                dtype=np.float32,
            ).reshape(len(labels), *class_data.shape)
        _write_raster(
            run_dir / f"{filename_prefix}_{probability_kind}_{version}.tif",
            probability_data,
            nodata=probability_nodata,
        )

        if with_mosaic:
            _write_raster(
                run_dir / f"{name}_class_mosaic.tif",
                class_data,
                nodata=255,
            )
        return run_dir

    return _make
