"""Window the 25 national class mosaics to the Legal Amazon states.

Outputs (work/):
  grid.json        window on the national MODIS sinusoidal grid
  stack.u8         25 x H x W pinned class codes, 2002..2025 from the year-sweep mosaics and
                   2026 from the v1-base runs (same recipe as every earlier year)
  v2_2026.u8       the shipped (refined-recipe) 2026 mosaic, used only for the consensus test
  prov.u8          provenance: 1 + index into ALL_UFS of the state model that wrote each pixel
  labels.json      every state-year's class list, canned flag and crop-modelled flag
  qa_stack.json    per-state-year class counts vs each run's areas.json
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio import features
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from shapely import union_all

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALL_UFS,
    CANNED_CLASSES,
    CODE,
    CROP_CLASSES,
    LA_UFS,
    NY,
    OUTPUT,
    REPO,
    WORK,
    YEARS,
    read_json,
    write_json,
)

from agro_predictor import runs
from agro_predictor.roi import boundary_path, load_roi

log = logging.getLogger("stack")


def _load_mosaic_builder():
    spec = importlib.util.spec_from_file_location(
        "build_national_mosaic", REPO / "scripts" / "build_national_mosaic.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mosaic_path(year: int) -> Path:
    return OUTPUT / "year-sweep" / str(year) / f"brazil_class_mosaic_{year}.tif"


def state_raster(run_dir: Path) -> Path:
    path = run_dir / f"{run_dir.name}_class_mosaic_clipped.tif"
    if path.is_file():
        return path
    tiles = list(run_dir.glob("TERRA_MODIS_*_class_*_clipped.tif"))
    if len(tiles) != 1:
        raise FileNotFoundError(f"no clipped class raster in {run_dir}")
    return tiles[0]


def run_labels(run_dir: Path) -> list[str]:
    return [entry.name for entry in runs.load_manifest(run_dir).legend]


def check_grids() -> tuple:
    """Gate: every input mosaic shares one transform and shape."""
    with rasterio.open(mosaic_path(YEARS[0])) as ref:
        crs, transform, shape = ref.crs, ref.transform, (ref.height, ref.width)
    for year in YEARS:
        with rasterio.open(mosaic_path(year)) as src:
            if src.transform != transform or (src.height, src.width) != shape or src.crs != crs:
                raise SystemExit(f"mosaic {year} is not on the reference grid")
    return crs, transform, shape


def legal_amazon_window(crs, transform, shape) -> tuple[Window, dict]:
    """Window covering the 9 Legal-Amazon states (whole MA), snapped to the pixel grid."""
    geoms = [load_roi(boundary_path(uf)).to_crs(crs).geometry.union_all() for uf in LA_UFS]
    minx, miny, maxx, maxy = union_all(geoms).bounds
    px = transform.a
    col0 = max(0, int(np.floor((minx - transform.c) / px)) - 2)
    col1 = min(shape[1], int(np.ceil((maxx - transform.c) / px)) + 2)
    row0 = max(0, int(np.floor((transform.f - maxy) / px)) - 2)
    row1 = min(shape[0], int(np.ceil((transform.f - miny) / px)) + 2)
    window = Window(col0, row0, col1 - col0, row1 - row0)
    wt = window_transform(window, transform)
    grid = {
        "crs_wkt": crs.to_wkt(),
        "transform": list(wt)[:6],
        "width": int(window.width),
        "height": int(window.height),
        "col_off": col0,
        "row_off": row0,
        "pixel_m": px,
        "pixel_km2": px * px / 1e6,
    }
    return window, grid


def provenance(crs, wt, out_shape) -> np.ndarray:
    """Replay the mosaic's alphabetical first-wins paste using the clipping polygons."""
    prov = np.zeros(out_shape, dtype=np.uint8)
    for index, uf in enumerate(ALL_UFS):
        geom = load_roi(boundary_path(uf)).to_crs(crs).geometry.union_all()
        mask = features.rasterize(
            [(geom, 1)], out_shape=out_shape, transform=wt, all_touched=False, dtype=np.uint8
        )
        np.copyto(prov, np.uint8(index + 1), where=(mask == 1) & (prov == 0))
    return prov


def paste_runs(run_dirs: dict[str, Path], wt, out_shape, builder, global_code) -> np.ndarray:
    """Paste per-state class rasters onto the window, first state alphabetically wins."""
    canvas = np.zeros(out_shape, dtype=np.uint8)
    px = wt.a
    for uf in sorted(run_dirs):
        run_dir = run_dirs[uf]
        lut = builder.build_lut(run_labels(run_dir), global_code, uf=uf, run_dir=run_dir)
        with rasterio.open(state_raster(run_dir)) as src:
            col = round((src.bounds.left - wt.c) / px)
            row = round((wt.f - src.bounds.top) / px)
            c0, r0 = max(col, 0), max(row, 0)
            c1, r1 = min(col + src.width, out_shape[1]), min(row + src.height, out_shape[0])
            if c1 <= c0 or r1 <= r0:
                continue
            data = src.read(1, window=Window(c0 - col, r0 - row, c1 - c0, r1 - r0))
        data = lut[data]
        target = canvas[r0:r1, c0:c1]
        np.copyto(target, data, where=(data > 0) & (target == 0))
    return canvas


def label_table() -> dict:
    """Class list per (year, state) for the runs each mosaic actually used, plus 2026 variants."""
    table: dict[str, dict] = {}
    for year in YEARS[:-1]:
        sources = read_json(mosaic_path(year).with_name(f"national_legend_{year}.json"))["sources"]
        table[str(year)] = {uf: OUTPUT / src.split("/")[0] for uf, src in sources.items()}
    shipped_2026 = read_json(mosaic_path(2026).with_name("national_legend_2026.json"))["sources"]
    table["2026v2"] = {uf: OUTPUT / src.split("/")[0] for uf, src in shipped_2026.items()}
    table["2026"] = {
        uf: OUTPUT / f"{uf.lower()}-2025-2026"
        for uf in ALL_UFS
        if (OUTPUT / f"{uf.lower()}-2025-2026").is_dir()
    }
    out = {}
    for key, dirs in table.items():
        out[key] = {}
        for uf, run_dir in dirs.items():
            labels = run_labels(run_dir)
            out[key][uf] = {
                "run": run_dir.name,
                "labels": labels,
                "canned": bool(CANNED_CLASSES.intersection(labels)),
                "crop": bool(CROP_CLASSES.intersection(labels)),
            }
    return out


def qa_counts(stack_year: np.ndarray, prov: np.ndarray, run_dir: Path, uf: str) -> dict:
    """Compare a state's pixel counts in the stack with its run's areas.json (by class name)."""
    sel = stack_year[prov == ALL_UFS.index(uf) + 1]
    counts = np.bincount(sel, minlength=256)
    rows = [r for r in read_json(run_dir / "areas.json")["rows"] if r.get("name")]
    ref = {r["name"]: int(r["pixels"]) for r in rows}
    worst = 0.0
    for name, pixels in ref.items():
        got = int(counts[CODE[name]])
        if pixels >= 2000:
            worst = max(worst, abs(got - pixels) / pixels)
    total_ref, total_got = sum(ref.values()), int(np.count_nonzero(sel))
    return {
        "total_ref": total_ref,
        "total_got": total_got,
        "total_rel": (total_got - total_ref) / total_ref,
        "worst_class_rel": worst,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    WORK.mkdir(parents=True, exist_ok=True)
    builder = _load_mosaic_builder()
    from agro_predictor import config

    global_code = builder.build_global_code_map(config.CLASSES)
    assert all(global_code[name] == code for name, code in CODE.items()), "legend codes drifted"

    crs, transform, shape = check_grids()
    window, grid = legal_amazon_window(crs, transform, shape)
    write_json(WORK / "grid.json", grid)
    out_shape = (grid["height"], grid["width"])
    wt = window_transform(window, transform)
    log.info(
        "window %s x %s px (%.0f Mpx)",
        grid["width"],
        grid["height"],
        window.width * window.height / 1e6,
    )

    prov = provenance(crs, wt, out_shape)
    prov.tofile(WORK / "prov.u8")
    log.info("provenance done")

    stack = np.memmap(WORK / "stack.u8", dtype=np.uint8, mode="w+", shape=(NY, *out_shape))
    for i, year in enumerate(YEARS[:-1]):
        with rasterio.open(mosaic_path(year)) as src:
            stack[i] = src.read(1, window=window)
        log.info("stacked %s", year)

    labels = label_table()
    write_json(WORK / "labels.json", labels)

    v1_dirs = {uf: OUTPUT / labels["2026"][uf]["run"] for uf in labels["2026"]}
    stack[NY - 1] = paste_runs(v1_dirs, wt, out_shape, builder, global_code)
    with rasterio.open(mosaic_path(2026)) as src:
        v2 = src.read(1, window=window)
    v2.tofile(WORK / "v2_2026.u8")
    stack.flush()
    log.info("2026 v1 paste + shipped v2 done")

    qa = {}
    for i, year in enumerate(YEARS):
        key = str(year)
        for uf in LA_UFS:
            run_dir = OUTPUT / labels[key][uf]["run"]
            qa[f"{uf}-{year}"] = qa_counts(stack[i], prov, run_dir, uf)
    worst = max(qa.values(), key=lambda r: abs(r["total_rel"]))
    worst_class = max(r["worst_class_rel"] for r in qa.values())
    write_json(WORK / "qa_stack.json", qa)
    log.info("QA worst total rel %.5f; worst class rel %.5f", worst["total_rel"], worst_class)
    if abs(worst["total_rel"]) > 0.002 or worst_class > 0.002:
        log.error("GATE FAIL: stack does not reproduce areas.json within 0.2%%")
        return 1
    log.info("GATE PASS: stack reproduces every Legal-Amazon state-year within 0.2%%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
