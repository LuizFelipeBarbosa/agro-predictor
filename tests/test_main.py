import argparse
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from agro_predictor import __main__ as cli
from agro_predictor import config
from agro_predictor.__main__ import _apply_overrides, _parse_args, _parse_extra_bbox, main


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
    assert args.extra_classes == ()


def test_make_samples_out_parses_as_path():
    args = _parse_args(["make-samples", "--out", "custom/samples.csv"])

    assert args.out == Path("custom/samples.csv")


def test_make_samples_optional_class_and_recipe_options_parse():
    args = _parse_args(
        ["make-samples", "--recipe", "v3x", "--extra-classes", "Other_Crop,Future_Crop"]
    )

    assert args.recipe == "v3x"
    assert args.extra_classes == ("Other_Crop", "Future_Crop")


def test_make_samples_help_documents_recipe_and_extra_classes(capsys):
    with pytest.raises(SystemExit, match="0"):
        _parse_args(["make-samples", "--help"])

    help_text = capsys.readouterr().out
    assert "--recipe" in help_text
    assert "--extra-classes" in help_text


@pytest.mark.parametrize("command", ["make-samples", "run", "validate"])
def test_recipe_help_choices_include_v3x(command, capsys):
    with pytest.raises(SystemExit, match="0"):
        _parse_args([command, "--help"])

    assert "v3x" in capsys.readouterr().out


class _FakeSampleFrame:
    empty = False

    def __init__(self):
        self.attrs = {"legend_version": "mb-c10-v3"}

    def __len__(self):
        return 1

    def to_csv(self, path, *, index):
        assert index is False
        Path(path).write_text("label\nOther_Crop\n", encoding="utf-8")


def _record_make_samples_extra_classes(monkeypatch, tmp_path, arguments):
    recorded = []
    fake_mapbiomas = types.ModuleType("agro_predictor.mapbiomas")

    def record_call(*args, extra_classes=(), **kwargs):
        recorded.append(tuple(extra_classes))

    fake_mapbiomas.stability_years_for = lambda crop_year_end: (2023, 2024)
    fake_mapbiomas.pool_cache_key = lambda *args, extra_classes=(), **kwargs: (
        record_call(extra_classes=extra_classes) or "0123456789abcdef"
    )
    fake_mapbiomas.sample_state = lambda *args, extra_classes=(), **kwargs: (
        record_call(extra_classes=extra_classes) or _FakeSampleFrame()
    )
    fake_mapbiomas.class_map_for_state = lambda *args, extra_classes=(): (
        record_call(extra_classes=extra_classes) or {41: "Other_Crop"}
    )
    fake_mapbiomas.write_sample_sidecar = lambda *args, extra_classes=(), **kwargs: record_call(
        extra_classes=extra_classes
    )
    monkeypatch.setitem(sys.modules, "agro_predictor.mapbiomas", fake_mapbiomas)
    monkeypatch.setattr(
        cli,
        "_write_sample_split",
        lambda frame, dest: (
            dest.with_name("samples_train.csv"),
            dest.with_name("samples_holdout.csv"),
        ),
    )

    result = main(["make-samples", "--out", str(tmp_path / "samples.csv"), *arguments])

    assert result == 0
    return recorded


def test_make_samples_uses_recipe_extra_classes(monkeypatch, tmp_path):
    recorded = _record_make_samples_extra_classes(monkeypatch, tmp_path, ["--recipe", "v3x"])

    assert recorded == [("Other_Crop",)] * 4


def test_make_samples_explicit_extra_classes_override_recipe(monkeypatch, tmp_path):
    recorded = _record_make_samples_extra_classes(
        monkeypatch,
        tmp_path,
        ["--recipe", "v3x", "--extra-classes", ""],
    )

    assert recorded == [()] * 4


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


def test_apply_overrides_keeps_zero_and_skips_none():
    original = config.smoke()
    args = argparse.Namespace(num_trees=0, multicores=0, bands=None)

    updated = _apply_overrides(original, args, ("num_trees", "multicores", "bands"))

    assert updated.num_trees == 0
    assert updated.multicores == 0
    assert updated.bands == original.bands


def test_run_dispatch_applies_zero_and_smoothing_overrides(monkeypatch):
    recorded = []
    pipeline = types.ModuleType("agro_predictor.pipeline")
    pipeline.run = recorded.append
    monkeypatch.setitem(sys.modules, "agro_predictor.pipeline", pipeline)

    result = main(["run", "--preset", "smoke", "--num-trees", "0", "--smooth-window-size", "5"])

    assert result == 0
    assert recorded[0].num_trees == 0
    assert recorded[0].smooth_window_size == 5


def test_run_dispatch_applies_recipe_before_explicit_overrides(monkeypatch):
    recorded = []
    pipeline = types.ModuleType("agro_predictor.pipeline")
    pipeline.run = recorded.append
    monkeypatch.setitem(sys.modules, "agro_predictor.pipeline", pipeline)

    result = main(["run", "--preset", "smoke", "--recipe", "v3", "--num-trees", "50"])

    assert result == 0
    assert recorded[0].num_trees == 50
    assert recorded[0].bands == config.RECIPES["v3"].bands
    assert recorded[0].recipe == "v3"


@pytest.mark.parametrize("command", ["run", "validate"])
def test_footprint_classes_parse_as_tuple(command):
    args = _parse_args([command, "--footprint-classes", "Urban,Coffee", "--prior-tau", "0.25"])

    assert args.footprint_classes == ("Urban", "Coffee")
    assert args.prior_tau == 0.25


def test_footprint_classes_reject_unknown_name_at_parse_time(capsys):
    with pytest.raises(SystemExit):
        _parse_args(["run", "--footprint-classes", "Urban,Orchard"])

    error = capsys.readouterr().err
    assert "Orchard" in error
    assert "Coffee, Rice, Sugarcane, Urban" in error


def test_validate_dispatch_applies_zero_override(monkeypatch):
    recorded = []
    pipeline = types.ModuleType("agro_predictor.pipeline")

    def validate(cfg, *, holdout_csv):
        recorded.append((cfg, holdout_csv))

    pipeline.validate = validate
    monkeypatch.setitem(sys.modules, "agro_predictor.pipeline", pipeline)

    result = main(["validate", "--preset", "smoke", "--num-trees", "0"])

    assert result == 0
    assert recorded[0][0].num_trees == 0
    assert recorded[0][1] is None


@pytest.mark.subprocess
def test_build_parser_does_not_import_heavy_modules():
    code = """
import sys
from agro_predictor.__main__ import _build_parser
_build_parser()
heavy = {'geopandas', 'rasterio', 'pandas', 'PIL', 'shapely'}
assert not heavy & set(sys.modules), sorted(heavy & set(sys.modules))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
