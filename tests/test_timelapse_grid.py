import json
import math

import numpy as np
import pytest

from agro_predictor import config, roi
from agro_predictor.timelapse.grid import boundary_overlay, load_grid, state_mask, state_window

pytestmark = [pytest.mark.repo_data, pytest.mark.slow]


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    missing = [uf for uf in config.ALL_UFS if not roi.boundary_path(uf).exists()]
    if missing:
        pytest.skip(f"Missing local UF boundary file(s): {', '.join(missing)}")

    isolated_root = tmp_path_factory.mktemp("timelapse_root")
    (isolated_root / "grid.json").write_text(
        (config.TIMELAPSE_ROOT / "grid.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(config, "TIMELAPSE_ROOT", isolated_root)
        yield load_grid()


def test_grid_has_exact_pixel_size_and_aligned_origin(grid):
    assert grid.transform.a == 250.0
    assert grid.transform.e == -250.0
    assert grid.transform.c % 250 == 0
    assert grid.transform.f % 250 == 0


def test_grid_id_round_trips_through_json(grid):
    with (config.TIMELAPSE_ROOT / "grid.json").open(encoding="utf-8") as source:
        payload = json.load(source)
    assert payload["grid_id"] == grid.grid_id == "brazil_albers_250m_v1"


def test_second_load_returns_identical_grid_spec(grid):
    assert load_grid() == grid
    assert load_grid() == grid


def test_state_window_stays_inside_national_grid(grid):
    window = state_window(grid, "MT")
    assert window.col_off >= 0
    assert window.row_off >= 0
    assert window.col_off + window.width <= grid.width
    assert window.row_off + window.height <= grid.height


def test_state_mask_matches_window_and_contains_background(grid):
    window = state_window(grid, "MT")
    mask = state_mask(grid, "MT")
    assert mask.dtype == np.bool_
    assert mask.shape == (window.height, window.width)
    assert mask.any()
    assert (~mask).any()


def test_mato_grosso_mask_area_is_close_to_reference(grid):
    area_km2 = state_mask(grid, "MT").sum() * 0.0625
    assert area_km2 == pytest.approx(903_357, rel=0.15)


def test_boundary_overlay_has_decimated_grid_shape_and_alpha_values(grid):
    decimation = 32
    overlay = boundary_overlay(grid, decimation)
    assert overlay.dtype == np.uint8
    assert overlay.shape == (
        math.ceil(grid.height / decimation),
        math.ceil(grid.width / decimation),
    )
    assert set(np.unique(overlay)) == {0, 255}
