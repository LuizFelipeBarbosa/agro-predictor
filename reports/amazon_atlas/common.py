"""Shared paths, constants and helpers for the Amazon Frontier Atlas build."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parent
REPO = BUILD.parents[1]
OUTPUT = REPO / "output"
KIT = OUTPUT / "amazon-report"
RAW = KIT / "raw"
WORK = KIT / "work"
SITE = KIT / "site"
ASSETS = SITE / "assets"

YEARS = tuple(range(2002, 2027))  # crop-year end: 2002 = crop year 2001/02
NY = len(YEARS)
LA_UFS = ("AC", "AM", "AP", "MA", "MT", "PA", "RO", "RR", "TO")
ALL_UFS = tuple(
    sorted(
        [
            "AC",
            "AL",
            "AM",
            "AP",
            "BA",
            "CE",
            "DF",
            "ES",
            "GO",
            "MA",
            "MG",
            "MS",
            "MT",
            "PA",
            "PB",
            "PE",
            "PI",
            "PR",
            "RJ",
            "RN",
            "RO",
            "RR",
            "RS",
            "SC",
            "SE",
            "SP",
            "TO",
        ]
    )
)

# Pinned national legend codes (scripts/build_national_mosaic.py, catalog order).
CODE = {
    "Cerrado": 1, "Forest": 2, "Pasture": 3, "Planted_Forest": 4, "Soybean": 5,
    "Sugarcane": 6, "Water": 7, "Wetland": 8, "Grassland": 9, "Soy_Corn": 10,
    "Soy_Cotton": 11, "Soy_Fallow": 12, "Soy_Millet": 13, "Rice": 14, "Coffee": 15,
    "Cotton": 16, "Urban": 17, "Bare": 18,
}  # fmt: skip
CANNED_CLASSES = frozenset({"Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet", "Soy_Sorghum"})
CROP_CLASSES = frozenset({"Soybean", "Rice", "Cotton", "Coffee", "Other_Crop"} | CANNED_CLASSES)

# Per-pixel tokens used by the trajectory method.
U, F, W, S, P, C, R = range(7)
TOKEN_NAMES = ("unknown", "forest", "wetland", "savanna", "pasture", "crop", "other")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload, *, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_grid() -> dict:
    """The Legal-Amazon window on the national MODIS sinusoidal grid (written by 02_stack)."""
    return read_json(WORK / "grid.json")


def open_plane(name: str, *, mode: str = "r", dtype=np.uint8, count: int | None = None):
    """Memory-map a raster plane (or a stack of planes) stored in work/."""
    grid = load_grid()
    shape = (
        (grid["height"], grid["width"]) if count is None else (count, grid["height"], grid["width"])
    )
    return np.memmap(WORK / name, dtype=dtype, mode=mode, shape=shape)
