import argparse
import sys
from pathlib import Path

import pytest

from agro_predictor.__main__ import _parse_args, _parse_extra_bbox


def test_constrain_urban_options_parse(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "constrain-urban",
            "--dir",
            "output/example",
            "--max-distance-m",
            "1500.5",
        ],
    )

    args = _parse_args()

    assert args.dir == Path("output/example")
    assert isinstance(args.dir, Path)
    assert args.max_distance_m == 1500.5
    assert isinstance(args.max_distance_m, float)


@pytest.mark.parametrize("command", ["prefetch", "run", "validate"])
def test_bands_cli_option_parses_uppercase_tuple(monkeypatch, command):
    monkeypatch.setattr(
        sys,
        "argv",
        ["agro-predictor", command, "--bands", "ndvi,Evi,red,nir,mir"],
    )

    args = _parse_args()

    assert args.bands == ("NDVI", "EVI", "RED", "NIR", "MIR")


def test_validate_model_options_parse(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "validate",
            "--num-trees",
            "500",
            "--mtry",
            "3",
            "--rebalance",
            "400,250",
        ],
    )

    args = _parse_args()

    assert args.num_trees == 500
    assert args.mtry == 3
    assert args.rebalance == (400, 250)


def test_make_samples_extra_bbox_parses_with_expected_types(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "make-samples",
            "--extra-bbox",
            "-40.5,-18.5,-39.85,-17.9,15",
        ],
    )

    args = _parse_args()

    assert args.extra_bbox == [(-40.5, -18.5, -39.85, -17.9, 15)]
    assert all(isinstance(value, float) for value in args.extra_bbox[0][:4])
    assert isinstance(args.extra_bbox[0][4], int)


def test_make_samples_extra_bbox_is_repeatable(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "make-samples",
            "--extra-bbox",
            "-40.5,-18.5,-39.85,-17.9,15",
            "--extra-bbox",
            "-55,-24,-54,-23,8",
        ],
    )

    args = _parse_args()

    assert args.extra_bbox == [
        (-40.5, -18.5, -39.85, -17.9, 15),
        (-55.0, -24.0, -54.0, -23.0, 8),
    ]


def test_make_samples_extra_bbox_defaults_to_none(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["agro-predictor", "make-samples"])

    args = _parse_args()

    assert args.extra_bbox is None


def test_parse_extra_bbox_returns_typed_tuple():
    result = _parse_extra_bbox(" -40.5, -18.5, -39.85, -17.9, 15 ")

    assert result == (-40.5, -18.5, -39.85, -17.9, 15)
    assert all(isinstance(value, float) for value in result[:4])
    assert isinstance(result[4], int)


@pytest.mark.parametrize("value", ["-40,-18,-39,-17", "-40,-18,-39,-17,5,extra"])
def test_parse_extra_bbox_rejects_wrong_part_count(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_extra_bbox(value)


@pytest.mark.parametrize(
    "value",
    ["west,-18,-39,-17,5", "-40,-18,-39,-17,many"],
)
def test_parse_extra_bbox_rejects_non_numeric_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_extra_bbox(value)


@pytest.mark.parametrize("windows", ["0", "-1"])
def test_parse_extra_bbox_requires_positive_window_count(windows):
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_extra_bbox(f"-40,-18,-39,-17,{windows}")


def test_run_smoothing_options_parse(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agro-predictor",
            "run",
            "--smooth-window-size",
            "5",
            "--smooth-neigh-fraction",
            "0.3",
            "--smooth-smoothness",
            "12",
            "--smooth-per-tile",
        ],
    )

    args = _parse_args()

    assert args.smooth_window_size == 5
    assert args.smooth_neigh_fraction == 0.3
    assert args.smooth_smoothness == 12.0
    assert args.smooth_per_tile is True


def test_run_smoothing_options_default_to_none(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["agro-predictor", "run"])

    args = _parse_args()

    assert args.smooth_window_size is None
    assert args.smooth_neigh_fraction is None
    assert args.smooth_smoothness is None
    assert args.smooth_per_tile is False


def test_run_smoothing_zero_survives_override_filter(monkeypatch):
    from agro_predictor.__main__ import _smoothing_overrides

    monkeypatch.setattr(
        sys,
        "argv",
        ["agro-predictor", "run", "--smooth-smoothness", "0"],
    )

    args = _parse_args()
    overrides = _smoothing_overrides(args)

    assert overrides["smooth_smoothness"] == 0


def test_run_smoothing_per_tile_survives_override_filter(monkeypatch):
    from agro_predictor.__main__ import _smoothing_overrides

    monkeypatch.setattr(
        sys,
        "argv",
        ["agro-predictor", "run", "--smooth-per-tile"],
    )

    args = _parse_args()
    overrides = _smoothing_overrides(args)

    assert overrides["smooth_per_tile"] is True
