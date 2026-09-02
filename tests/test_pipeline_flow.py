import json
import sys
from collections import Counter
from dataclasses import replace
from importlib import import_module
from types import ModuleType
from unittest.mock import MagicMock

import pandas as pd
import pytest

_PYSITS_NAMES = (
    "read_rds",
    "sits_accuracy_summary",
    "sits_classify",
    "sits_cube",
    "sits_get_class",
    "sits_get_data",
    "sits_get_probs",
    "sits_kfold_validate",
    "sits_label_classification",
    "sits_labels",
    "sits_reduce_imbalance",
    "sits_rfor",
    "sits_smooth",
    "sits_timeline",
    "sits_train",
    "sits_validate",
    "load_samples",
    "sits_bands",
    "sits_select",
    "summary",
)

_BEHAVIOR_PYSITS_NAMES = (
    "sits_cube",
    "sits_timeline",
    "load_samples",
    "sits_select",
    "sits_rfor",
    "sits_train",
    "sits_classify",
    "sits_smooth",
    "sits_label_classification",
    "sits_labels",
)


def _install_fake_pysits() -> None:
    fake_pysits = ModuleType("pysits")
    for name in _PYSITS_NAMES:
        setattr(fake_pysits, name, MagicMock(name=name))
    sys.modules["pysits"] = fake_pysits


_install_fake_pysits()

config = import_module("agro_predictor.config")
pipeline = import_module("agro_predictor.pipeline")
runs = import_module("agro_predictor.runs")


def _stub_run_dependencies(monkeypatch):
    cube = object()
    samples = object()
    model = object()
    probabilities = object()
    smoothed = object()
    class_map = object()

    monkeypatch.setattr(pipeline, "build_cube", lambda run_config: cube)
    monkeypatch.setattr(pipeline, "load_labels", lambda: pd.DataFrame())
    monkeypatch.setattr(
        pipeline,
        "_load_training_samples",
        lambda run_config, run_cube, output_dir: samples,
    )
    monkeypatch.setattr(pipeline, "_maybe_rebalance", lambda value, run_config: value)
    monkeypatch.setattr(pipeline, "_make_ml_method", lambda run_config: object())
    monkeypatch.setattr(pipeline, "sits_train", lambda value, method: model)
    monkeypatch.setattr(pipeline, "_save_rds", lambda value, path: None)
    monkeypatch.setattr(pipeline, "load_roi", lambda roi: {"resolved": True})
    monkeypatch.setattr(
        pipeline,
        "sits_classify",
        lambda run_cube, **kwargs: probabilities,
    )
    monkeypatch.setattr(
        pipeline,
        "_smooth_probabilities",
        lambda value, run_config, output_dir: smoothed,
    )
    monkeypatch.setattr(
        pipeline,
        "sits_label_classification",
        lambda value, **kwargs: class_map,
    )
    monkeypatch.setattr(
        pipeline,
        "sits_labels",
        lambda value: ["Cerrado", "Forest", "Urban"],
    )
    monkeypatch.setattr(
        pipeline,
        "_write_optional_review",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(pipeline, "_finalize", lambda *args, **kwargs: None)


@pytest.mark.parametrize(
    ("case_name", "smoothing_overrides", "expected_optional_kwargs"),
    [
        pytest.param("defaults", {}, {}, id="defaults"),
        pytest.param(
            "window-smoothness",
            {"smooth_window_size": 5, "smooth_smoothness": 10},
            {"window_size": 5, "smoothness": 10},
            id="window-and-smoothness",
        ),
        pytest.param(
            "neighbor-fraction",
            {"smooth_neigh_fraction": 0.75},
            {"neigh_fraction": 0.75},
            id="neighbor-fraction",
        ),
    ],
)
def test_run_drives_the_canned_samples_flow_without_r(
    monkeypatch,
    tmp_path,
    case_name,
    smoothing_overrides,
    expected_optional_kwargs,
):
    fake_pysits = sys.modules["pysits"]
    for name in _BEHAVIOR_PYSITS_NAMES:
        getattr(fake_pysits, name).reset_mock(return_value=True, side_effect=True)

    call_order = []
    rfor_kwargs = []
    smooth_kwargs = []
    cube = object()
    ml_method = object()
    model = object()
    probs = object()
    smoothed = object()
    class_map = object()
    labels = ["Cerrado", "Forest", "Pasture"]

    def record_call(name, result):
        def call(*args, **kwargs):
            call_order.append(name)
            return result

        return call

    def record_rfor(**kwargs):
        rfor_kwargs.append(kwargs)
        return ml_method

    def record_smooth(probs_cube, **kwargs):
        assert probs_cube is probs
        call_order.append("sits_smooth")
        smooth_kwargs.append(kwargs)
        return smoothed

    fake_pysits.sits_cube.side_effect = record_call("sits_cube", cube)
    fake_pysits.sits_timeline.side_effect = lambda obj: [
        f"2023-{index:02d}-01" for index in range(1, 24)
    ]
    fake_pysits.load_samples.return_value = pd.DataFrame(
        {"label": ["Cerrado", "Forest", "Pasture"]}
    )
    fake_pysits.sits_select.side_effect = lambda samples, bands: samples
    fake_pysits.sits_rfor.side_effect = record_rfor
    fake_pysits.sits_train.side_effect = record_call("sits_train", model)
    fake_pysits.sits_classify.side_effect = record_call("sits_classify", probs)
    fake_pysits.sits_smooth.side_effect = record_smooth
    fake_pysits.sits_label_classification.side_effect = record_call(
        "sits_label_classification", class_map
    )
    fake_pysits.sits_labels.return_value = labels

    save_rds_calls = []
    finalize_calls = []
    monkeypatch.setattr(pipeline, "_save_rds", lambda obj, path: save_rds_calls.append((obj, path)))
    monkeypatch.setattr(
        pipeline,
        "_finalize",
        lambda output_dir, name, run_config: finalize_calls.append((output_dir, name, run_config)),
    )
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path)
    run_config = replace(
        config.smoke(),
        name=f"pipeline-flow-{case_name}",
        use_labels=False,
        **smoothing_overrides,
    )

    result = pipeline.run(run_config)

    assert call_order == [
        "sits_cube",
        "sits_train",
        "sits_classify",
        "sits_smooth",
        "sits_label_classification",
    ]
    expected_smooth_kwargs = {
        "output_dir": str(run_config.output_dir),
        "memsize": run_config.memsize_gb,
        "multicores": run_config.multicores,
        "version": run_config.version,
        **expected_optional_kwargs,
    }
    assert smooth_kwargs == [expected_smooth_kwargs]
    assert rfor_kwargs == [{"num_trees": run_config.num_trees}]

    manifest = runs.load_manifest(run_config.output_dir)
    assert [entry.name for entry in manifest.legend] == labels
    assert manifest.version == run_config.version
    assert manifest.start_date == run_config.start_date
    assert manifest.end_date == run_config.end_date
    assert manifest.bands == tuple(run_config.bands)

    assert result == run_config.output_dir
    assert finalize_calls == [(run_config.output_dir, run_config.name, run_config)]
    assert save_rds_calls == [(model, run_config.output_dir / "model.rds")]


def test_class_counts_uses_dataframe_labels():
    samples = pd.DataFrame({"label": ["A", "A", "B"]})

    assert pipeline._class_counts(samples) == Counter({"A": 2, "B": 1})


def test_class_counts_falls_back_to_the_r_instance():
    class _FakeRInstance:
        def rx2(self, name):
            return ["Soy", "Soy", "Pasture"]

    class _FakeSamples:
        _instance = _FakeRInstance()

    assert pipeline._class_counts(_FakeSamples()) == Counter({"Soy": 2, "Pasture": 1})


def test_state_run_applies_prior_before_footprints_and_records_tau(monkeypatch, tmp_path):
    _stub_run_dependencies(monkeypatch)
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path)
    run_config = replace(
        config.full_state("MS"),
        name="state-prior-flow",
        use_labels=False,
        prior_tau=0.5,
    )
    prior = {"Cerrado": 0.2, "Forest": 0.7, "Urban": 0.1}
    calls = []

    def compute_state_prior(uf, year):
        calls.append(("compute", uf, year))
        return prior

    def apply_class_prior(output_dir, *, prior, tau):
        calls.append(("apply", output_dir, prior, tau))
        return {"pixels_changed": 2}

    def constrain_footprints(output_dir, *, classes, footprint_year):
        calls.append(("footprints", output_dir, classes, footprint_year))
        return {"Urban": {"reclassified_pixels": 1}}

    monkeypatch.setattr(pipeline.postprocess, "compute_state_prior", compute_state_prior)
    monkeypatch.setattr(pipeline.postprocess, "apply_class_prior", apply_class_prior)
    monkeypatch.setattr(pipeline.postprocess, "constrain_footprints", constrain_footprints)

    pipeline.run(run_config)

    assert calls == [
        ("compute", "MS", 2024),
        ("apply", run_config.output_dir, prior, 0.5),
        ("footprints", run_config.output_dir, run_config.footprint_classes, 2024),
    ]
    manifest = json.loads((run_config.output_dir / "run_labels.json").read_text(encoding="utf-8"))
    assert manifest["prior_tau"] == 0.5
    assert "recipe" not in manifest


def test_default_state_run_skips_prior_and_omits_postprocessing_manifest_fields(
    monkeypatch,
    tmp_path,
):
    _stub_run_dependencies(monkeypatch)
    monkeypatch.setattr(config, "OUTPUT_ROOT", tmp_path)
    run_config = replace(
        config.full_state("MS"),
        name="state-default-postprocessing",
        use_labels=False,
    )
    calls = []

    def unexpected_prior_call(*args, **kwargs):
        pytest.fail("the class prior must not run when prior_tau is None")

    def constrain_footprints(output_dir, *, classes, footprint_year):
        calls.append((output_dir, classes, footprint_year))
        return {"Urban": {"reclassified_pixels": 0}}

    monkeypatch.setattr(pipeline.postprocess, "compute_state_prior", unexpected_prior_call)
    monkeypatch.setattr(pipeline.postprocess, "apply_class_prior", unexpected_prior_call)
    monkeypatch.setattr(pipeline.postprocess, "constrain_footprints", constrain_footprints)

    pipeline.run(run_config)

    assert calls == [(run_config.output_dir, ("Urban",), 2024)]
    manifest = json.loads((run_config.output_dir / "run_labels.json").read_text(encoding="utf-8"))
    assert "prior_tau" not in manifest
    assert "footprint_classes" not in manifest
    assert "recipe" not in manifest
