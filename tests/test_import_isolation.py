import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_MODULES = [
    "agro_predictor.config",
    "agro_predictor.class_catalog",
    "agro_predictor.runs",
    "agro_predictor.areas",
    "agro_predictor.validation",
    "agro_predictor.postprocess",
    "agro_predictor.prefetch",
    "agro_predictor.labels",
    "agro_predictor.mapbiomas",
    "agro_predictor.roi",
    "agro_predictor.timelapse.grid",
    "agro_predictor.timelapse.counter",
    "agro_predictor.timelapse.render",
]

LABELER_MODULES = [
    "agro_predictor.labeler.app",
    "agro_predictor.labeler.candidates",
    "agro_predictor.labeler.exports",
    "agro_predictor.labeler.runs_api",
    "agro_predictor.labeler.imagery.bdc_sentinel",
]

CASES = [
    ("base-no-pysits", BASE_MODULES, {"pysits", "rpy2"}),
    (
        "base-no-labeler-extra",
        BASE_MODULES,
        {"fastapi", "sqlalchemy", "rio_tiler", "uvicorn", "pystac"},
    ),
    ("labeler-no-pysits", LABELER_MODULES, {"pysits", "rpy2"}),
]


@pytest.mark.subprocess
@pytest.mark.parametrize("name,modules,forbidden", CASES, ids=[case[0] for case in CASES])
def test_modules_do_not_import(name, modules, forbidden):
    import_statements = "; ".join(f"import {module}" for module in modules)
    code = (
        f"import sys; {import_statements}; "
        f"leaked = set(sys.modules) & {forbidden!r}; "
        "print(', '.join(sorted(leaked))); "
        "sys.exit(bool(leaked))"
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, (
        f"case {name!r} imported forbidden module(s): {completed.stdout.strip()}\n"
        f"stderr:\n{completed.stderr}"
    )
