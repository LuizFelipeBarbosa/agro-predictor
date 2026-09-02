import json
import logging
import os

import numpy as np
import pytest
import rasterio
from affine import Affine
from PIL import Image
from rasterio.crs import CRS
from rasterio.windows import Window

from agro_predictor import config
from agro_predictor.timelapse import render
from agro_predictor.timelapse.grid import GridSpec
from agro_predictor.timelapse.manifest import manifest_path
from agro_predictor.timelapse.styles import OUTSIDE_COLOR


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMELAPSE_ROOT", tmp_path / "timelapse")
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path / "output")


@pytest.fixture
def grid():
    return GridSpec(
        grid_id="tiny-grid",
        crs_wkt=CRS.from_epsg(4326).to_wkt(),
        transform=Affine(250, 0, 0, 0, -250, 0),
        width=60,
        height=50,
        nodata=-3000,
    )


@pytest.fixture
def synthetic_geometry(grid, monkeypatch):
    land = np.ones((grid.height, grid.width), dtype=bool)
    land[20:30, :2] = False
    boundaries = np.zeros(land.shape, dtype=np.uint8)
    boundaries[2:-2, 30] = 255

    window = Window(col_off=10, row_off=8, width=30, height=28)
    state = np.zeros((28, 30), dtype=bool)
    state[2:-2, 2:-2] = True

    monkeypatch.setattr(render, "load_grid", lambda: grid)
    monkeypatch.setattr(render, "national_mask", lambda _grid, _decimation: land)
    monkeypatch.setattr(render, "boundary_overlay", lambda _grid, _decimation: boundaries)
    monkeypatch.setattr(render, "state_window", lambda _grid, _uf: window)
    monkeypatch.setattr(render, "state_mask", lambda _grid, _uf: state)
    return land, boundaries, state


def write_composite(grid, month, values):
    path = render.composite_path(month)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=grid.width,
        height=grid.height,
        count=1,
        dtype="int16",
        nodata=grid.nodata,
        crs=grid.crs_wkt,
        transform=grid.transform,
    ) as destination:
        destination.write(values.astype(np.int16), 1)
    return path


def test_fill_state_observes_carries_and_expires_values(grid):
    fill = render.FillState(grid, max_age_months=2)
    missing = np.full((grid.height, grid.width), grid.nodata, dtype=np.int16)

    fill.update(missing)
    assert not fill.valid.any()

    observed = missing.copy()
    observed[4, 5] = 4321
    fill.update(observed)
    assert fill.valid[4, 5]
    assert fill.filled[4, 5] == 4321

    fill.update(missing)
    assert fill.valid[4, 5]
    assert fill.filled[4, 5] == 4321

    fill.update(missing)
    assert fill.valid[4, 5]
    fill.update(missing)
    assert not fill.valid[4, 5]
    assert fill.filled[4, 5] == 4321


def test_national_frames_are_even_masked_and_differ_only_at_boundaries(grid, synthetic_geometry):
    land, boundaries, _ = synthetic_geometry
    month = "2003-07"
    write_composite(grid, month, np.full((grid.height, grid.width), 4500, dtype=np.int16))
    counter_path = config.TIMELAPSE_ROOT / "counter.json"
    counter_path.write_text(
        json.dumps({"label": "Area", "unit": "ha", "values": {"2003": 1234567}}),
        encoding="utf-8",
    )

    render.render_range(
        [month],
        targets={"national"},
        annotations={"stamp", "counter", "boundaries"},
    )

    annotated_path, no_boundaries_path = render.national_frame_paths(month, "natural")
    with Image.open(annotated_path) as source:
        annotated = np.array(source)
    with Image.open(no_boundaries_path) as source:
        no_boundaries = np.array(source)

    assert annotated.shape[:2] == (50, 60)
    assert annotated.shape[0] % 2 == 0
    assert annotated.shape[1] % 2 == 0
    assert np.all(annotated[~land] == OUTSIDE_COLOR)
    assert np.all(no_boundaries[~land] == OUTSIDE_COLOR)

    differing = np.any(annotated != no_boundaries, axis=2)
    assert differing.any()
    assert not np.any(differing & (boundaries == 0))

    with manifest_path(month).open(encoding="utf-8") as source:
        manifest = json.load(source)
    assert manifest["stages"]["render"]["natural"]["national"] is True
    assert manifest["stages"]["render"]["natural"]["national_nb"] is True


def test_state_frame_is_transparent_outside_mask_and_has_boundary_stroke(grid, synthetic_geometry):
    _, _, state = synthetic_geometry
    month = "2004-01"
    write_composite(grid, month, np.full((grid.height, grid.width), 5000, dtype=np.int16))

    render.render_range([month], targets={"uf"}, ufs=("XX",), annotations=set())

    output_path = render.state_frame_path(month, "XX", "natural")
    with Image.open(output_path) as source:
        pixels = np.array(source)
    assert pixels.shape == (28, 30, 4)
    assert np.all(pixels[~state, 3] == 0)
    assert np.any(np.all(pixels[..., :3] == (60, 60, 65), axis=2) & (pixels[..., 3] == 255))

    with manifest_path(month).open(encoding="utf-8") as source:
        manifest = json.load(source)
    assert manifest["stages"]["render"]["natural"]["uf.XX"] is True


def test_state_frame_stamp_is_visible_outside_mask(grid, synthetic_geometry):
    _, _, state = synthetic_geometry
    month = "2004-02"
    write_composite(grid, month, np.full((grid.height, grid.width), 5000, dtype=np.int16))

    render.render_range([month], targets={"uf"}, ufs=("XX",), annotations={"stamp"})

    output_path = render.state_frame_path(month, "XX", "natural")
    with Image.open(output_path) as source:
        pixels = np.array(source)

    rows = np.indices(state.shape)[0]
    bottom_stamp_region = rows >= state.shape[0] // 2
    assert np.any(pixels[..., 3][~state & bottom_stamp_region] > 0)
    assert np.all(pixels[:2, :2, 3] == 0)


def test_existing_frames_are_skipped_unless_force(grid, synthetic_geometry):
    month = "2005-02"
    write_composite(grid, month, np.full((grid.height, grid.width), 6000, dtype=np.int16))
    arguments = {
        "targets": {"national"},
        "annotations": set(),
    }

    render.render_range([month], **arguments)
    output_path, _ = render.national_frame_paths(month, "natural")
    os.utime(output_path, ns=(1, 1))

    render.render_range([month], **arguments)
    assert output_path.stat().st_mtime_ns == 1

    render.render_range([month], force=True, **arguments)
    assert output_path.stat().st_mtime_ns != 1


def test_missing_composite_is_skipped_without_manifest_or_frame(grid, synthetic_geometry, caplog):
    month = "2006-03"
    caplog.set_level(logging.INFO, logger="agro_predictor")

    render.render_range([month], targets={"national"})

    assert "Composite missing" in caplog.text
    assert not render.national_frame_paths(month, "natural")[0].exists()
    assert not manifest_path(month).exists()
