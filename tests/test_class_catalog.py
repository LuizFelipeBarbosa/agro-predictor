import json
import subprocess
import sys
from pathlib import Path

import pytest

from agro_predictor import class_catalog, config


def test_catalog_preserves_class_styles_and_order():
    expected = [
        ("Cerrado", "Cerrado (savanna)", "#a1d99b"),
        ("Forest", "Forest", "#00441b"),
        ("Pasture", "Pasture", "#fee391"),
        ("Planted_Forest", "Eucalyptus / planted forest", "#238b45"),
        ("Soybean", "Soybean (any rotation)", "#fe9929"),
        ("Sugarcane", "Sugarcane", "#dd3497"),
        ("Water", "Water", "#225ea8"),
        ("Wetland", "Wetland", "#41b6c4"),
        ("Grassland", "Grassland", "#d9f0a3"),
        ("Soy_Corn", "Soy → corn", "#ec7014"),
        ("Soy_Cotton", "Soy → cotton", "#807dba"),
        ("Soy_Fallow", "Soy → fallow", "#fdd0a2"),
        ("Soy_Millet", "Soy → millet", "#d94801"),
        ("Rice", "Rice", "#982c9e"),
        ("Coffee", "Coffee", "#8b4513"),
        ("Cotton", "Cotton", "#f781bf"),
        ("Urban", "Urban / built-up", "#af2a2a"),
        ("Bare", "Bare / sand / rock", "#c9b48a"),
    ]

    catalog = class_catalog.load_catalog()

    assert [(entry.name, entry.display, entry.color) for entry in catalog] == expected
    assert [(style.name, style.display, style.color) for style in config.CLASSES] == expected


def test_catalog_groups_and_selection_metadata():
    catalog = class_catalog.load_catalog()
    groups = {entry.name: entry.group for entry in catalog}

    assert class_catalog.GROUPS == (
        "crop_rotation",
        "managed_vegetation",
        "natural_cover",
        "water",
        "other",
    )
    assert {name for name, group in groups.items() if group == "other"} == {"Urban", "Bare"}
    assert {name for name, group in groups.items() if group == "crop_rotation"} == {
        "Soybean",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
        "Sugarcane",
        "Rice",
        "Coffee",
        "Cotton",
    }
    assert {name for name, group in groups.items() if group == "managed_vegetation"} == {
        "Pasture",
        "Planted_Forest",
    }
    assert {name for name, group in groups.items() if group == "natural_cover"} == {
        "Cerrado",
        "Forest",
        "Grassland",
        "Wetland",
    }
    assert {name for name, group in groups.items() if group == "water"} == {"Water"}
    assert {entry.name for entry in catalog if entry.requires_temporal_evidence} == {
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
    }
    assert all(entry.human_selectable for entry in catalog)
    assert class_catalog.catalog_entry("Bare").aliases == ("Bare_Sand",)
    assert all(entry.aliases == () for entry in catalog if entry.name != "Bare")
    assert "generic/default choice" in class_catalog.catalog_entry("Soybean").description


def test_catalog_entry_accepts_aliases(monkeypatch):
    entry = class_catalog.CatalogEntry(
        name="Canonical",
        display="Canonical",
        color="#000000",
        group="natural_cover",
        description="A test entry.",
        requires_temporal_evidence=False,
        human_selectable=True,
        aliases=("Legacy",),
    )
    monkeypatch.setattr(class_catalog, "load_catalog", lambda: (entry,))

    assert class_catalog.catalog_entry("Canonical") is entry
    assert class_catalog.catalog_entry("Legacy") is entry
    with pytest.raises(KeyError, match="Valid names: Canonical"):
        class_catalog.catalog_entry("legacy")


def test_catalog_validation_reports_all_problems(tmp_path, monkeypatch):
    invalid_catalog = [
        {
            "name": "Alpha",
            "display": "",
            "color": "#ABCDEF",
            "group": "unknown",
            "description": "",
            "requires_temporal_evidence": False,
            "human_selectable": True,
            "aliases": ["ALPHA"],
        },
        {
            "name": "alpha",
            "display": "Alpha",
            "color": "#000000",
            "group": "natural_cover",
            "description": "Another class.",
            "requires_temporal_evidence": False,
            "human_selectable": True,
            "aliases": [],
        },
    ]
    catalog_path = tmp_path / "class_catalog.json"
    catalog_path.write_text(json.dumps(invalid_catalog), encoding="utf-8")
    original_path = class_catalog._CATALOG_PATH
    monkeypatch.setattr(class_catalog, "_CATALOG_PATH", catalog_path)
    class_catalog.load_catalog.cache_clear()

    try:
        with pytest.raises(ValueError) as raised:
            class_catalog.load_catalog()
    finally:
        monkeypatch.setattr(class_catalog, "_CATALOG_PATH", original_path)
        class_catalog.load_catalog.cache_clear()

    message = str(raised.value)
    assert "missing or empty required string field 'display'" in message
    assert "missing or empty required string field 'description'" in message
    assert "unknown group 'unknown'" in message
    assert "color '#ABCDEF'" in message
    assert message.count("duplicate name or alias") == 2


def test_importing_class_catalog_does_not_import_heavy_modules():
    repo_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, agro_predictor.class_catalog; "
                "assert 'pysits' not in sys.modules; "
                "assert 'matplotlib' not in sys.modules; "
                "assert 'agro_predictor.areas' not in sys.modules; "
                "assert 'agro_predictor.pipeline' not in sys.modules"
            ),
        ],
        check=True,
        cwd=repo_root,
    )
