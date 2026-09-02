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
