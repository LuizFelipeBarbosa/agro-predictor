#!/usr/bin/env python3
"""Build the unified Forest & Furrow research publication.

Consolidates all research outputs from the project into one self-contained
tabbed site under `output/forest-furrow/site/`:

  - Tab 1 (Brazil Overview): 27-state MODIS EVI canopy loss (2000–2026) and
    25-year national classified crop census (2001/02–2025/26).
  - Tab 2 (Legal Amazon): pixel-by-pixel forest -> pasture -> soy relay,
    lag distributions, biome split, protected-land barrier, 9 states, and
    top frontier municipalities from `output/amazon-report/`.
  - Tab 3 (Ground Checks): 7 high-resolution Landsat true-colour lenses
    (2001 / 2011 / 2025) with site land-use trajectories.
  - Tab 4 (Audit & Methods): 11-series national benchmark calibration,
    Mato Grosso soy verification, 42 state-level Olofsson 95% CI cross-checks
    from `output/scorecard/`, Legal Amazon PRODES calibration, recipes,
    revision history, and provenance.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from shapely.geometry import Point, Polygon, box

BUILD = Path(__file__).resolve().parent
REPO = BUILD.parents[1]
OUTPUT = REPO / "output"
SITE = OUTPUT / "forest-furrow" / "site"
ASSETS = SITE / "assets"
AMAZON_ASSETS = OUTPUT / "amazon-report" / "site" / "assets"

YEARS = tuple(range(2002, 2027))
SOY_CLASSES = ("Soybean", "Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet", "Soy_Sorghum")
CORE_CROP_CLASSES = (*SOY_CLASSES, "Sugarcane", "Rice")
ALL_CROP_CLASSES = (*CORE_CROP_CLASSES, "Cotton", "Coffee")
MT_CHECK_YEARS = (2002, 2008, 2012, 2015, 2020, 2024, 2025, 2026)
LA_STATES = ("MT", "PA", "RO", "MA", "TO", "AM", "AC", "RR", "AP")
LA_STATE_NAMES = {
    "MT": "Mato Grosso",
    "PA": "Pará",
    "RO": "Rondônia",
    "MA": "Maranhão",
    "TO": "Tocantins",
    "AM": "Amazonas",
    "AC": "Acre",
    "RR": "Roraima",
    "AP": "Amapá",
}

# Warm archival paper RGB used behind alpha=0 pixels to avoid dark fringes during resampling.
PAPER_RGB: tuple[int, int, int] = (248, 246, 241)
FOREIGN_GROUND_RGB: tuple[int, int, int] = (234, 230, 220)

# Restrained botanical / cartographic palette tuned for warm archival paper (#F8F6F1).
MOSAIC_COLORS: dict[int, str] = {
    0: "#f8f6f1",
    1: "#cfd6c1",  # Cerrado
    2: "#24523a",  # Forest
    3: "#e6d8a8",  # Pasture
    4: "#3f6f52",  # Planted_Forest
    5: "#c45d26",  # Soybean
    6: "#8b3a62",  # Sugarcane
    7: "#6b8d9e",  # Water
    8: "#8eaab2",  # Wetland
    9: "#dce1ca",  # Grassland
    10: "#c45d26",  # Soy_Corn
    11: "#c45d26",  # Soy_Cotton
    12: "#c45d26",  # Soy_Fallow
    13: "#c45d26",  # Soy_Millet
    14: "#485f8f",  # Rice
    15: "#7b5539",  # Coffee
    16: "#b97a94",  # Cotton
    17: "#9e3f3b",  # Urban
    18: "#cbc0aa",  # Bare
}

EVI_TARGET_W = 1200
RO_TARGET_W = 900
CROP_TARGET_W = 1040


def _read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _git_short_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    if len(a) != len(b) or len(a) < 3:
        return None
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    left -= left.mean()
    right -= right.mean()
    denom = math.sqrt(float(np.dot(left, left) * np.dot(right, right)))
    if denom == 0:
        return None
    val = float(np.dot(left, right) / denom)
    return val if math.isfinite(val) else None


def _compare(model: dict[int, float], ref: dict[int, float]) -> dict:
    years = sorted(model.keys() & ref.keys())
    m_vals = [float(model[y]) for y in years]
    r_vals = [float(ref[y]) for y in years]
    ratios = [m / r for m, r in zip(m_vals, r_vals, strict=True) if r > 0]
    corr = _pearson(m_vals, r_vals)
    verdict = "weak"
    if corr is not None and corr >= 0.90:
        verdict = "strong"
    elif corr is not None and corr >= 0.75:
        verdict = "partial"
    return {
        "years": [years[0], years[-1]] if years else [],
        "n": len(years),
        "r": None if corr is None else round(corr, 3),
        "mean_ratio": None if not ratios else round(float(np.mean(ratios)), 3),
        "median_ratio": None if not ratios else round(float(np.median(ratios)), 3),
        "verdict": verdict,
    }


def _clean_evi_frame(src_png: Path, mask_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove baked-in white date/counter text from a national _nb EVI PNG."""
    arr = np.asarray(Image.open(src_png).convert("RGB")).copy()
    h, w, _ = arr.shape
    if mask_2d.shape != (h, w):
        mask_img = Image.fromarray(mask_2d.astype(np.uint8) * 255).resize(
            (w, h), Image.Resampling.NEAREST
        )
        land = np.asarray(mask_img) > 0
    else:
        land = mask_2d.astype(bool)

    arr[~land] = PAPER_RGB

    text_zone = np.zeros((h, w), dtype=bool)
    text_zone[:170, :620] = True
    text_zone[h - 170 :, :1600] = True
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    neutral = (np.abs(r - g) < 28) & (np.abs(g - b) < 28) & (np.abs(r - b) < 28)
    bright = (r > 135) & (g > 135) & (b > 135)
    dark_shadow = (r < 65) & (g < 85) & (b < 65)
    stroke = text_zone & land & ((neutral & bright) | dark_shadow)
    if stroke.any():
        dilated = stroke.copy()
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                shifted = np.roll(np.roll(stroke, dy, axis=0), dx, axis=1)
                dilated |= shifted
        dilated &= text_zone & land
        ys, xs = np.nonzero(dilated)
        for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
            y0, y1 = max(0, y - 10), min(h, y + 11)
            x0, x1 = max(0, x - 10), min(w, x + 11)
            patch_ok = land[y0:y1, x0:x1] & ~dilated[y0:y1, x0:x1]
            if patch_ok.any():
                arr[y, x] = np.median(arr[y0:y1, x0:x1][patch_ok], axis=0).astype(np.uint8)
    return arr, land


def _rondonia_crop_box(img_h: int, img_w: int) -> tuple[int, int, int, int]:
    """Compute pixel bounding box of Rondônia (+ margin) on the national EVI frame."""
    grid = _read_json(REPO / "data/timelapse/grid.json")
    assert isinstance(grid, dict)
    ro = gpd.read_file(REPO / "data/roi/ro_boundary.geojson").to_crs(grid["crs_wkt"])
    xmin, ymin, xmax, ymax = ro.total_bounds
    pad = 120_000.0
    t = grid["transform"]
    dx, x0, dy, y0 = float(t[0]), float(t[2]), float(t[4]), float(t[5])
    scale_x = img_w / float(grid["width"])
    scale_y = img_h / float(grid["height"])
    c0 = max(0, int(((xmin - pad) - x0) / dx * scale_x))
    c1 = min(img_w, int(((xmax + pad) - x0) / dx * scale_x))
    r0 = max(0, int(((ymax + pad) - y0) / dy * scale_y))
    r1 = min(img_h, int(((ymin - pad) - y0) / dy * scale_y))
    return (c0, r0, c1, r1)


def _geom_to_svg_paths(geom, to_px, min_ring_pts: int = 4) -> list[str]:
    if geom.is_empty:
        return []
    polys: list[Polygon] = []
    if geom.geom_type == "Polygon":
        polys = [geom]
    elif geom.geom_type == "MultiPolygon":
        polys = list(geom.geoms)
    elif geom.geom_type == "GeometryCollection":
        for g in geom.geoms:
            if g.geom_type == "Polygon":
                polys.append(g)
            elif g.geom_type == "MultiPolygon":
                polys.extend(g.geoms)

    paths: list[str] = []
    for poly in polys:
        coords = list(poly.exterior.coords)
        if len(coords) < min_ring_pts:
            continue
        pts = [to_px(x, y) for x, y in coords]
        seg = [f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"]
        for px, py in pts[1:-1]:
            seg.append(f"L{px:.1f},{py:.1f}")
        seg.append("Z")
        paths.append("".join(seg))
    return paths


def build_map_overlays(
    evi_src_size: tuple[int, int],
    evi_target_size: tuple[int, int],
    ro_box: tuple[int, int, int, int],
    ro_target_size: tuple[int, int],
    crop_target_size: tuple[int, int],
) -> dict:
    """Project all 27 IBGE state borders and key place labels into EVI, RO, and Crop pixel space."""
    roi_files = sorted((REPO / "data/roi").glob("*_boundary.geojson"))
    frames = [gpd.read_file(p)[["geometry"]] for p in roi_files]
    states = gpd.GeoDataFrame(
        {"uf": [p.stem.split("_")[0].upper() for p in roi_files]},
        geometry=[f.geometry.iloc[0] for f in frames],
        crs=frames[0].crs,
    )

    grid = _read_json(REPO / "data/timelapse/grid.json")
    assert isinstance(grid, dict)
    t = grid["transform"]
    dx, x0, dy, y0 = float(t[0]), float(t[2]), float(t[4]), float(t[5])
    src_w, src_h = evi_src_size
    evi_w, evi_h = evi_target_size
    sx_evi = evi_w / float(grid["width"])
    sy_evi = evi_h / float(grid["height"])

    def albers_to_evi(x: float, y: float) -> tuple[float, float]:
        return ((x - x0) / dx * sx_evi, (y - y0) / dy * sy_evi)

    states_albers = states.to_crs(grid["crs_wkt"])
    evi_paths: list[str] = []
    for geom in states_albers.geometry:
        simp = geom.simplify(7000.0, preserve_topology=True)
        evi_paths.extend(_geom_to_svg_paths(simp, albers_to_evi))

    c0, r0, c1, r1 = ro_box
    ro_w, ro_h = ro_target_size
    src_sx = src_w / float(grid["width"])
    src_sy = src_h / float(grid["height"])

    def albers_to_ro(x: float, y: float) -> tuple[float, float]:
        gx = (x - x0) / dx * src_sx
        gy = (y - y0) / dy * src_sy
        return (
            (gx - c0) / (c1 - c0) * ro_w,
            (gy - r0) / (r1 - r0) * ro_h,
        )

    rx0 = x0 + (c0 / src_sx) * dx
    rx1 = x0 + (c1 / src_sx) * dx
    ry0 = y0 + (r0 / src_sy) * dy
    ry1 = y0 + (r1 / src_sy) * dy
    ro_clip_poly = box(
        min(rx0, rx1) - 40_000,
        min(ry0, ry1) - 40_000,
        max(rx0, rx1) + 40_000,
        max(ry0, ry1) + 40_000,
    )
    ro_paths: list[str] = []
    for geom in states_albers.geometry:
        clipped = geom.intersection(ro_clip_poly)
        if not clipped.is_empty:
            simp = clipped.simplify(2500.0, preserve_topology=True)
            ro_paths.extend(_geom_to_svg_paths(simp, albers_to_ro))

    sample_tif = OUTPUT / f"year-sweep/{YEARS[-1]}/brazil_class_mosaic_{YEARS[-1]}.tif"
    crop_w, crop_h = crop_target_size
    with rasterio.open(sample_tif) as ds:
        crop_crs = ds.crs
        ct = ds.transform
        c_dx, c_x0, c_dy, c_y0 = float(ct.a), float(ct.c), float(ct.e), float(ct.f)
        c_sx = crop_w / float(ds.width)
        c_sy = crop_h / float(ds.height)

    def sinu_to_crop(x: float, y: float) -> tuple[float, float]:
        return ((x - c_x0) / c_dx * c_sx, (y - c_y0) / c_dy * c_sy)

    states_sinu = states.to_crs(crop_crs)
    crop_paths: list[str] = []
    for geom in states_sinu.geometry:
        simp = geom.simplify(7000.0, preserve_topology=True)
        crop_paths.extend(_geom_to_svg_paths(simp, sinu_to_crop))

    nat_label_specs = [
        ("Amazonas", -64.2, -4.3),
        ("Rondônia", -63.0, -10.9),
        ("Mato Grosso", -56.6, -15.0),
        ("MATOPIBA", -46.2, -9.2),
        ("São Paulo", -48.6, -22.2),
    ]
    ro_label_specs = [
        ("Rondônia", -61.3, -11.4),
        ("BR-364 fishbone", -61.2, -9.9),
        ("Bolivia", -65.2, -12.6),
    ]

    def _project_labels(specs: list[tuple[str, float, float]], crs, to_px) -> list[dict]:
        pts_gdf = gpd.GeoDataFrame(
            {"name": [s[0] for s in specs]},
            geometry=[Point(s[1], s[2]) for s in specs],
            crs="EPSG:4326",
        ).to_crs(crs)
        out = []
        for name, pt in zip(pts_gdf["name"], pts_gdf.geometry, strict=True):
            px, py = to_px(pt.x, pt.y)
            out.append({"name": name, "x": round(px, 1), "y": round(py, 1)})
        return out

    return {
        "evi": {
            "w": evi_w,
            "h": evi_h,
            "d": " ".join(evi_paths),
            "labels": _project_labels(nat_label_specs, grid["crs_wkt"], albers_to_evi),
        },
        "ro": {
            "w": ro_w,
            "h": ro_h,
            "d": " ".join(ro_paths),
            "labels": _project_labels(ro_label_specs, grid["crs_wkt"], albers_to_ro),
        },
        "crop": {
            "w": crop_w,
            "h": crop_h,
            "d": " ".join(crop_paths),
            "labels": _project_labels(nat_label_specs, crop_crs, sinu_to_crop),
        },
    }


def build_evi_images() -> tuple[dict, tuple[int, int], tuple[int, int, int, int]]:
    """Export transparent-ground national EVI and paper-ground Rondônia WebPs."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    mask = np.load(REPO / "data/timelapse/masks-cache/brazil_albers_250m_v1_national_mask_8.npy")
    frames_dir = OUTPUT / "timelapse/frames/national/natural"
    meta: dict = {}
    src_size = (0, 0)
    ro_box = (0, 0, 0, 0)

    for year in (2001, 2026):
        src = frames_dir / f"{year}-07_nb.png"
        clean_rgb, land = _clean_evi_frame(src, mask)
        h, w, _ = clean_rgb.shape
        src_size = (w, h)

        alpha = (land.astype(np.uint8)) * 255
        rgba = np.dstack([clean_rgb, alpha])
        im_rgba = Image.fromarray(rgba, mode="RGBA")
        target_h = round(h * (EVI_TARGET_W / w))
        im_rgba.resize((EVI_TARGET_W, target_h), Image.Resampling.LANCZOS).save(
            ASSETS / f"evi_{year}.webp", format="WEBP", quality=88, method=5
        )
        meta["national_size"] = [EVI_TARGET_W, target_h]

        ro_rgb = clean_rgb.copy()
        ro_rgb[~land] = FOREIGN_GROUND_RGB
        im_ro_full = Image.fromarray(ro_rgb, mode="RGB")
        ro_box = _rondonia_crop_box(h, w)
        ro_crop = im_ro_full.crop(ro_box)
        ro_h = round(ro_crop.height * (RO_TARGET_W / ro_crop.width))
        ro_crop.resize((RO_TARGET_W, ro_h), Image.Resampling.LANCZOS).save(
            ASSETS / f"ro_{year}.webp", format="WEBP", quality=88, method=5
        )
        meta["rondonia_size"] = [RO_TARGET_W, ro_h]

    return meta, src_size, ro_box


def build_crop_maps() -> dict:
    """Render all 25 annual national land-use mosaics into transparent-ground WebP frames."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    lut = np.zeros((256, 4), dtype=np.uint8)
    lut[0] = (*PAPER_RGB, 0)
    for code, hex_col in MOSAIC_COLORS.items():
        if code == 0:
            continue
        lut[code] = (*_hex_to_rgb(hex_col), 255)

    target_h = 0
    for year in YEARS:
        tif = OUTPUT / f"year-sweep/{year}/brazil_class_mosaic_{year}.tif"
        with rasterio.open(tif) as ds:
            if target_h == 0:
                target_h = round(CROP_TARGET_W * (ds.height / ds.width))
            band = ds.read(
                1,
                out_shape=(target_h, CROP_TARGET_W),
                resampling=Resampling.nearest,
            )
        rgba = lut[band]
        Image.fromarray(rgba, mode="RGBA").save(
            ASSETS / f"crop_{year}.webp", format="WEBP", quality=86, method=4
        )
    return {"crop_map_size": [CROP_TARGET_W, target_h]}


def copy_lens_images() -> int:
    """Copy the 7x3 Landsat true-colour WebPs from amazon-report into Forest & Furrow assets."""
    src_root = AMAZON_ASSETS / "lens"
    if not src_root.exists():
        return 0
    copied = 0
    for site_dir in sorted(p for p in src_root.iterdir() if p.is_dir()):
        dst_dir = ASSETS / "lens" / site_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for yr in ("2001", "2011", "2025"):
            src_img = site_dir / f"landsat_{yr}.webp"
            if src_img.exists():
                shutil.copy2(src_img, dst_dir / src_img.name)
                copied += 1
    return copied


def build_amazon_data() -> dict | None:
    """Extract Legal Amazon trajectories, relay, biomes, protected areas, states, munis, lenses."""
    data_path = AMAZON_ASSETS / "data.json"
    if not data_path.exists():
        return None
    ad = _read_json(data_path)
    assert isinstance(ad, dict)
    regions = ad["regions"]
    la = regions["la"]
    years: list[int] = ad["meta"]["years"]

    # Official PRODES Amazon total across the 9 Legal Amazon states by year (2002..2025)
    prodes_am_by_state = ad["official"]["prodes_amazon"]
    prodes_am_br = []
    for y in years:
        vals = [float(st_map[str(y)]) for st_map in prodes_am_by_state.values() if str(y) in st_map]
        prodes_am_br.append(round(sum(vals), 1) if vals else None)

    annual = []
    c_orig = la["crop_new_by_origin"]
    for i, y in enumerate(years):
        annual.append(
            {
                "year": y,
                "crop_year": f"{y - 1}/{str(y)[2:]}",
                "loss_forest": round(float(la["loss_forest"][i]), 1),
                "loss_forest_pd": round(float(la["loss_forest_pd"][i]), 1),
                "loss_savanna": round(float(la["loss_savanna"][i]), 1),
                "prodes_amazon": prodes_am_br[i],
                "crop_new": round(float(la["crop_new"][i]), 1),
                "crop_from_forest": round(float(c_orig["forest cleared"][i]), 1),
                "crop_from_savanna": round(float(c_orig["savanna cleared"][i]), 1),
                "crop_from_pasture": round(float(c_orig["anthropic at start"][i]), 1),
                "regrowth": round(float(la["regrowth"][i]), 1),
            }
        )

    # Relay & origin breakdowns
    pathway_order = [
        ("pasture", "Pasture"),
        ("unstable", "Unstable / mosaic"),
        ("crop via pasture", "Crop via pasture"),
        ("direct to crop", "Direct to crop"),
        ("provisional", "Provisional (recent)"),
        ("crop, timing uncertain", "Crop, timing uncertain"),
        ("regrew", "Regrew to canopy"),
    ]
    fate_forest = [
        {"key": k, "label": lbl, "km2": round(float(la["pathway"].get(k, 0.0)), 1)}
        for k, lbl in pathway_order
    ]

    origin_order = [
        ("anthropic at start", "Already pasture / anthropic in 2001/02"),
        ("forest cleared", "Cleared forest (2002–2026)"),
        ("savanna cleared", "Cleared savanna / Cerrado"),
        ("unresolved", "Unresolved / mixed transition"),
        ("wetland cleared", "Cleared wetland"),
    ]
    crop_origin = [
        {"key": k, "label": lbl, "km2": round(float(la["origin"].get(k, 0.0)), 1)}
        for k, lbl in origin_order
    ]

    # Years-to-crop lag histograms (0..19 years)
    lag_forest = [round(float(v), 1) for v in la["lag_exact_forest"][:20]]
    lag_savanna = [round(float(v), 1) for v in la["lag_exact_savanna"][:20]]

    # Biome split (Amazon rainforest vs Cerrado savanna inside Legal Amazon)
    biomes = []
    for key, label in (("biome:amazon", "Amazon rainforest"), ("biome:cerrado", "Cerrado savanna")):
        r = regions[key]
        fl = sum(r["loss_forest"]) + r["loss_forest_undated"]
        sl = sum(r["loss_savanna"]) + r["loss_savanna_undated"]
        cn = sum(r["crop_new"]) + r["crop_new_undated"]
        biomes.append(
            {
                "id": key.split(":")[1],
                "label": label,
                "area_km2": round(float(r["area_km2"]), 1),
                "forest_loss_km2": round(float(fl), 1),
                "savanna_loss_km2": round(float(sl), 1),
                "new_crop_km2": round(float(cn), 1),
                "crop_2002_km2": round(float(r["raw"]["cropland"][0]), 1),
                "crop_2026_km2": round(float(r["raw"]["cropland"][-1]), 1),
            }
        )

    # Protected-land barrier inside Amazon biome
    prot_specs = [
        ("protect:amazon:unprotected", "Unprotected land"),
        ("protect:amazon:sustainable", "Sustainable-use UCs"),
        ("protect:amazon:strict", "Strict conservation units"),
        ("protect:amazon:indigenous", "Indigenous lands (TI)"),
    ]
    protected = []
    for key, label in prot_specs:
        r = regions[key]
        area = float(r["area_km2"])
        fl = float(sum(r["loss_forest"]) + r["loss_forest_undated"])
        cn = float(sum(r["crop_new"]) + r["crop_new_undated"])
        protected.append(
            {
                "id": key.split(":")[-1],
                "label": label,
                "area_km2": round(area, 1),
                "forest_loss_km2": round(fl, 1),
                "loss_pct": round((fl / area) * 100.0, 2) if area else 0.0,
                "new_crop_km2": round(cn, 1),
            }
        )

    # Nine Legal Amazon states
    states = []
    for uf in LA_STATES:
        r = regions[f"state:{uf}"]
        fl = float(sum(r["loss_forest"]) + r["loss_forest_undated"])
        sl = float(sum(r["loss_savanna"]) + r["loss_savanna_undated"])
        cn = float(sum(r["crop_new"]) + r["crop_new_undated"])
        c02 = float(r["raw"]["cropland"][0])
        c26 = float(r["raw"]["cropland"][-1])
        p02 = float(r["raw"]["pasture"][0])
        p26 = float(r["raw"]["pasture"][-1])
        states.append(
            {
                "uf": uf,
                "name": LA_STATE_NAMES[uf],
                "area_km2": round(float(r["area_km2"]), 1),
                "forest_loss_km2": round(fl, 1),
                "savanna_loss_km2": round(sl, 1),
                "new_crop_km2": round(cn, 1),
                "crop_2002_km2": round(c02, 1),
                "crop_2026_km2": round(c26, 1),
                "crop_delta_km2": round(c26 - c02, 1),
                "pasture_2002_km2": round(p02, 1),
                "pasture_2026_km2": round(p26, 1),
            }
        )

    # Top municipalities from munis.json
    top_clearing = []
    top_cropland = []
    munis_path = AMAZON_ASSETS / "munis.json"
    if munis_path.exists():
        munis = _read_json(munis_path)
        assert isinstance(munis, list)

        def _pack_muni(m: dict) -> dict:
            return {
                "name": m["name"],
                "uf": m["uf"],
                "area_km2": round(float(m.get("la_km2", m.get("area_km2", 0.0))), 0),
                "loss_total": round(float(m.get("loss_total", 0.0)), 1),
                "crop_new_total": round(float(m.get("crop_new_total", 0.0)), 1),
                "crop_2026": round(float(m.get("crop26", 0.0)), 1),
                "prodes_0825": round(float(m.get("prodes_0825", 0.0)), 1),
            }

        top_clearing = [
            _pack_muni(m)
            for m in sorted(munis, key=lambda x: float(x.get("loss_total", 0.0)), reverse=True)[:12]
        ]
        top_cropland = [
            _pack_muni(m)
            for m in sorted(munis, key=lambda x: float(x.get("crop_new_total", 0.0)), reverse=True)[
                :12
            ]
        ]

    # Calibration table (top 8 parameter sets by objective) + sensitivity + placebo + gates
    cal_rows = []
    for row in ad["calibration"]["table"][:8]:
        sc = row["scores"]
        cal_rows.append(
            {
                "params": row["params"],
                "lag": row["lag"],
                "objective": round(float(row["objective"]), 3),
                "br_ratio": round(float(sc["BR"]["ratio"]), 2),
                "br_r": round(float(sc["BR"]["r1" if row["lag"] == 1 else "r0"]), 2),
                "mt_ratio": round(float(sc["MT"]["ratio"]), 2),
                "mt_r": round(float(sc["MT"]["r1" if row["lag"] == 1 else "r0"]), 2),
                "pa_ratio": round(float(sc["PA"]["ratio"]), 2),
                "pa_r": round(float(sc["PA"]["r1" if row["lag"] == 1 else "r0"]), 2),
                "ro_ratio": round(float(sc["RO"]["ratio"]), 2),
                "ro_r": round(float(sc["RO"]["r1" if row["lag"] == 1 else "r0"]), 2),
                "am_ratio": round(float(sc["AM"]["ratio"]), 2),
                "am_r": round(float(sc["AM"]["r1" if row["lag"] == 1 else "r0"]), 2),
            }
        )

    best = ad["calibration"]["best"]
    best_br = best["scores"]["BR"]
    best_r = best_br["r1" if best["lag"] == 1 else "r0"]

    # Lenses (7 true-colour ground-check sites)
    lenses_out = []
    lenses_path = AMAZON_ASSETS / "lenses.json"
    if lenses_path.exists():
        raw_lenses = _read_json(lenses_path)
        assert isinstance(raw_lenses, list)
        # Order to start with Sorriso (forest-to-soy signature) then geographic arc
        preferred = [
            "sorriso",
            "rondonia",
            "br163",
            "xingu_cattle",
            "querencia",
            "balsas",
            "amacro",
        ]
        by_id = {item["id"]: item for item in raw_lenses}
        ordered = [by_id[i] for i in preferred if i in by_id] + [
            item for item in raw_lenses if item["id"] not in preferred
        ]
        for item in ordered:
            lenses_out.append(
                {
                    "id": item["id"],
                    "title": item["title"],
                    "place": item["place"],
                    "loss_km2": round(float(item["loss_km2"]), 1),
                    "crop_gain_km2": round(float(item["crop_gain_km2"]), 1),
                    "epochs": item["epochs"],
                    "series": {
                        k: [round(float(v), 1) for v in vals] for k, vals in item["series"].items()
                    },
                }
            )

    la_forest_loss = round(float(sum(la["loss_forest"]) + la["loss_forest_undated"]), 1)
    la_savanna_loss = round(float(sum(la["loss_savanna"]) + la["loss_savanna_undated"]), 1)
    la_new_crop = round(float(sum(la["crop_new"]) + la["crop_new_undated"]), 1)
    placebo = ad["validation"]["placebo"]
    sens_rows = ad["validation"]["sensitivity"]["rows"]
    median_lag = float(sens_rows[0]["median_lag_years"]) if sens_rows else 3.0
    gates_passed = sum(1 for g in ad.get("gates", []) if g.get("pass"))

    return {
        "headline": {
            "area_km2": round(float(la["area_km2"]), 0),
            "forest_loss_km2": la_forest_loss,
            "savanna_loss_km2": la_savanna_loss,
            "new_crop_km2": la_new_crop,
            "crop_2002_km2": round(float(la["raw"]["cropland"][0]), 1),
            "crop_2026_km2": round(float(la["raw"]["cropland"][-1]), 1),
            "crop_mult": round(
                float(la["raw"]["cropland"][-1]) / float(la["raw"]["cropland"][0]), 2
            ),
            "median_lag_years": median_lag,
            "cal_params": best["params"],
            "cal_ratio": round(float(best_br["ratio"]), 2),
            "cal_r": round(float(best_r), 2),
            "placebo_forest_km2": round(float(placebo["forest_km2"]), 0),
            "placebo_loss_km2": round(float(placebo["loss_km2"]), 1),
            "placebo_rate_pct_yr": round(float(placebo["rate_pct_per_year"]), 5),
            "gates_passed": gates_passed,
            "gates_total": len(ad.get("gates", [])),
        },
        "annual": annual,
        "fate_forest": fate_forest,
        "crop_origin": crop_origin,
        "lag_forest": lag_forest,
        "lag_savanna": lag_savanna,
        "biomes": biomes,
        "protected": protected,
        "states": states,
        "top_clearing": top_clearing,
        "top_cropland": top_cropland,
        "calibration": cal_rows,
        "lenses": lenses_out,
    }


def build_scorecard_olofsson() -> dict | None:
    """Load the latest Ground Truth Scorecard JSON for state-level Olofsson 95% CI cross-checks."""
    sc_dir = OUTPUT / "scorecard"
    if not sc_dir.exists():
        return None
    # Prefer v4-audit or latest timestamped json
    candidates = sorted(sc_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    sc_path = candidates[0]
    sc = _read_json(sc_path)
    assert isinstance(sc, dict)

    rows = []
    in_ci = 0
    for r in sc.get("state_areas", []):
        est = float(r["estimated_km2"])
        ci = float(r["ci95_km2"])
        mb = None if r.get("mapbiomas_km2") is None else float(r["mapbiomas_km2"])
        cb = None if r.get("conab_km2") is None else float(r["conab_km2"])
        inside = mb is not None and (est - ci) <= mb <= (est + ci)
        if inside:
            in_ci += 1
        rows.append(
            {
                "run": r["run"],
                "uf": r["uf"],
                "series": r["series"],
                "version": r["run"].split("-")[-1],
                "estimated_km2": round(est, 1),
                "ci95_km2": round(ci, 1),
                "mapped_km2": round(float(r["mapped_km2"]), 1),
                "conab_km2": None if cb is None else round(cb, 1),
                "mapbiomas_km2": None if mb is None else round(mb, 1),
                "in_ci95": inside,
            }
        )

    return {
        "source_file": sc_path.name,
        "generated_on": sc.get("generated_on"),
        "label": sc.get("label"),
        "holdout_runs": len(sc.get("holdouts", {})),
        "in_ci95_count": in_ci,
        "total_rows": len(rows),
        "rows": rows,
    }


def build_data() -> dict:
    """Assemble every verified series, table, and benchmark comparison from local files."""
    masked = _read_json(REPO / "data/timelapse/counter.json")
    attribution = _read_json(REPO / "data/timelapse/counter_attribution.json")
    legacy = _read_json(REPO / "data/timelapse/counter_legacy_unmasked.json")
    prodes = _read_json(REPO / "benchmarks/prodes_annual.json")
    conab = _read_json(REPO / "benchmarks/conab_state_series.json")
    mapbiomas = _read_json(REPO / "benchmarks/mapbiomas_state_series.json")
    assert isinstance(masked, dict) and isinstance(attribution, dict) and isinstance(legacy, dict)
    assert isinstance(prodes, dict) and isinstance(conab, dict) and isinstance(mapbiomas, dict)

    mv: dict[str, float] = {k: float(v) for k, v in masked["values"].items()}
    lv: dict[str, float] = {k: float(v) for k, v in legacy["values"].items()}
    months = sorted(mv)

    monthly_series = [{"m": m, "km2": round(mv[m], 1)} for m in months]

    attr_by_cal = {
        int(y): round(float(v), 1) for y, v in attribution.get("by_calendar_year", {}).items()
    }
    attr_by_prodes = {
        int(y): round(float(v), 1) for y, v in attribution.get("by_prodes_year", {}).items()
    }

    prodes_am = {int(y): float(v) for y, v in prodes["series"]["amazon"]["BR"].items()}
    prodes_ce_raw = {int(y): float(v) for y, v in prodes["series"]["cerrado"]["BR"].items()}
    cutoff = int(prodes["cerrado_biennial_until"])
    prodes_ce: dict[int, float] = {}
    for y, v in prodes_ce_raw.items():
        if y <= cutoff:
            prodes_ce[y - 1] = prodes_ce.get(y - 1, 0.0) + v / 2.0
            prodes_ce[y] = prodes_ce.get(y, 0.0) + v / 2.0
        else:
            prodes_ce[y] = prodes_ce.get(y, 0.0) + v
    prodes_combined = {
        y: round(prodes_am.get(y, 0.0) + prodes_ce.get(y, 0.0), 1)
        for y in sorted(prodes_am.keys() | prodes_ce.keys())
    }
    prodes_total = round(sum(prodes_am.values()) + sum(prodes_ce_raw.values()), 1)

    loss_annual = []
    base_2000 = round(mv.get("2000-12", 0.0), 1)
    for y in range(2001, 2027):
        end_m = "2026-07" if y == 2026 else f"{y}-12"
        prev_m = f"{y - 1}-12"
        cum = mv[end_m]
        prev = mv.get(prev_m, 0.0)
        delta = cum - prev
        loss_annual.append(
            {
                "year": y,
                "label": "2026 (thru Jul)" if y == 2026 else str(y),
                "delta_km2": round(delta, 1),
                "cum_km2": round(cum, 1),
                "attribution_km2": attr_by_cal.get(y),
                "prodes_km2": prodes_combined.get(y),
                "partial": y == 2026,
            }
        )

    quarters = []
    q_months = [m for m in months if m[5:] in ("01", "04", "07", "10")]
    for idx, m in enumerate(q_months):
        prev_val = mv[q_months[idx - 1]] if idx > 0 else 0.0
        q_idx = {"01": 0, "04": 1, "07": 2, "10": 3}[m[5:]]
        quarters.append(
            {
                "month": m,
                "year": int(m[:4]),
                "q": q_idx,
                "delta_km2": round(max(mv[m] - prev_val, 0.0), 1),
            }
        )

    confirmed_prodes_yr = {
        y: mv[f"{y}-07"] - mv[f"{y - 1}-07"]
        for y in range(2001, 2027)
        if f"{y}-07" in mv and f"{y - 1}-07" in mv
    }
    common_p = sorted(confirmed_prodes_yr.keys() & prodes_combined.keys())
    r_confirmed_prodes = _pearson(
        [confirmed_prodes_yr[y] for y in common_p],
        [prodes_combined[y] for y in common_p],
    )
    common_a = sorted(attr_by_prodes.keys() & prodes_combined.keys())
    r_attr_prodes = _pearson(
        [attr_by_prodes[y] for y in common_a],
        [prodes_combined[y] for y in common_a],
    )

    crop_rows = []
    model_by_series: dict[str, dict[int, float]] = {
        k: {}
        for k in (
            "soy",
            "sugarcane",
            "rice",
            "cotton",
            "coffee",
            "forest",
            "pasture",
            "cropland",
            "core_cropland",
        )
    }
    for y in YEARS:
        leg = _read_json(OUTPUT / f"year-sweep/{y}/national_legend_{y}.json")
        assert isinstance(leg, dict)
        st = leg["stats"]
        soy = sum(float(st.get(c, {}).get("km2", 0.0)) for c in SOY_CLASSES)
        cane = float(st.get("Sugarcane", {}).get("km2", 0.0))
        rice = float(st.get("Rice", {}).get("km2", 0.0))
        cotton = float(st.get("Cotton", {}).get("km2", 0.0))
        coffee = float(st.get("Coffee", {}).get("km2", 0.0))
        pasture = float(st.get("Pasture", {}).get("km2", 0.0))
        forest = float(st.get("Forest", {}).get("km2", 0.0))
        cerrado = float(st.get("Cerrado", {}).get("km2", 0.0))
        core_crop = soy + cane + rice
        all_crop = core_crop + cotton + coffee
        row = {
            "year": y,
            "crop_year": f"{y - 1}/{str(y)[2:]}",
            "soy": round(soy, 1),
            "sugarcane": round(cane, 1),
            "rice": round(rice, 1),
            "cotton": round(cotton, 1),
            "coffee": round(coffee, 1),
            "core_cropland": round(core_crop, 1),
            "all_cropland": round(all_crop, 1),
            "pasture": round(pasture, 1),
            "forest": round(forest, 1),
            "cerrado": round(cerrado, 1),
            "conab_soy": conab["series"]["soy"]["BR"].get(str(y)),
            "conab_sugarcane": conab["series"]["sugarcane"]["BR"].get(str(y)),
            "conab_rice": conab["series"]["rice"]["BR"].get(str(y)),
            "conab_coffee": conab["series"]["coffee"]["BR"].get(str(y)),
            "conab_cotton": conab["series"]["cotton"]["BR"].get(str(y)),
            "mb_agriculture": mapbiomas["series"]["Agriculture"]["BR"].get(str(y)),
            "mb_soy": mapbiomas["series"]["Soybean"]["BR"].get(str(y)),
            "mb_forest": mapbiomas["series"]["Forest"]["BR"].get(str(y)),
            "mb_pasture": mapbiomas["series"]["Pasture"]["BR"].get(str(y)),
        }
        crop_rows.append(row)
        model_by_series["soy"][y] = soy
        model_by_series["sugarcane"][y] = cane
        model_by_series["rice"][y] = rice
        model_by_series["cotton"][y] = cotton
        model_by_series["coffee"][y] = coffee
        model_by_series["forest"][y] = forest
        model_by_series["pasture"][y] = pasture
        model_by_series["cropland"][y] = all_crop
        model_by_series["core_cropland"][y] = core_crop

    def _ref_map(bench: dict, key: str) -> dict[int, float]:
        return {int(y): float(v) for y, v in bench["series"][key]["BR"].items()}

    audit_specs = [
        ("Soy", "CONAB planted", model_by_series["soy"], _ref_map(conab, "soy")),
        ("Soy", "MapBiomas soybean", model_by_series["soy"], _ref_map(mapbiomas, "Soybean")),
        (
            "Sugarcane",
            "CONAB harvested",
            model_by_series["sugarcane"],
            _ref_map(conab, "sugarcane"),
        ),
        (
            "Sugarcane",
            "MapBiomas sugarcane",
            model_by_series["sugarcane"],
            _ref_map(mapbiomas, "Sugarcane"),
        ),
        ("Rice", "CONAB all rice", model_by_series["rice"], _ref_map(conab, "rice")),
        ("Rice", "MapBiomas rice", model_by_series["rice"], _ref_map(mapbiomas, "Rice")),
        ("Coffee", "CONAB in production", model_by_series["coffee"], _ref_map(conab, "coffee")),
        ("Cotton", "CONAB planted", model_by_series["cotton"], _ref_map(conab, "cotton")),
        ("Forest", "MapBiomas forest", model_by_series["forest"], _ref_map(mapbiomas, "Forest")),
        (
            "Pasture",
            "MapBiomas pasture",
            model_by_series["pasture"],
            _ref_map(mapbiomas, "Pasture"),
        ),
        (
            "Cropland (all 5)",
            "MapBiomas agriculture",
            model_by_series["cropland"],
            _ref_map(mapbiomas, "Agriculture"),
        ),
    ]
    audit_table = [
        {"series": s, "reference": ref_lbl, **_compare(m_s, r_s)}
        for s, ref_lbl, m_s, r_s in audit_specs
    ]

    mt_soy_checks = []
    for y in MT_CHECK_YEARS:
        ap = OUTPUT / f"mt-{y - 1}-{y}/areas.json"
        if not ap.exists():
            continue
        ap_data = _read_json(ap)
        assert isinstance(ap_data, dict)
        rows = ap_data.get("rows", [])
        mt_soy = sum(float(r.get("km2", 0.0)) for r in rows if r.get("name") in SOY_CLASSES)
        c_val = conab["series"]["soy"]["MT"].get(str(y))
        m_val = mapbiomas["series"]["Soybean"]["MT"].get(str(y))
        mt_soy_checks.append(
            {
                "year": y,
                "crop_year": f"{y - 1}/{str(y)[2:]}",
                "model_km2": round(mt_soy, 1),
                "conab_km2": None if c_val is None else round(float(c_val), 1),
                "ratio_conab": None if not c_val else round(mt_soy / float(c_val), 2),
                "mapbiomas_km2": None if m_val is None else round(float(m_val), 1),
                "ratio_mapbiomas": None if not m_val else round(mt_soy / float(m_val), 2),
            }
        )

    first, last = crop_rows[0], crop_rows[-1]
    masked_total = round(mv["2026-07"], 1)
    legacy_total = round(lv["2026-07"], 1)
    core_added = round(last["core_cropland"] - first["core_cropland"], 1)
    all_added = round(last["all_cropland"] - first["all_cropland"], 1)
    forest_delta = round(last["forest"] - first["forest"], 1)

    return {
        "meta": {
            "built": datetime.now(tz=UTC).date().isoformat(),
            "commit": _git_short_head(),
            "edition": "Unified Research Publication (Brazil Overview · Legal Amazon · Ground Checks · Audit)",
            "loss_start": months[0],
            "loss_end": months[-1],
            "crop_years": len(YEARS),
        },
        "headline": {
            "masked_loss_km2": masked_total,
            "legacy_unmasked_loss_km2": legacy_total,
            "foreign_border_excess_km2": round(legacy_total - masked_total, 1),
            "prodes_total_km2": prodes_total,
            "masked_vs_prodes": round(masked_total / prodes_total, 3),
            "r_confirmed_prodes": None
            if r_confirmed_prodes is None
            else round(r_confirmed_prodes, 3),
            "r_attr_prodes": None if r_attr_prodes is None else round(r_attr_prodes, 3),
            "loss_2000_base_km2": base_2000,
            "core_cropland_2002_km2": first["core_cropland"],
            "core_cropland_2026_km2": last["core_cropland"],
            "core_cropland_added_km2": core_added,
            "core_cropland_mult": round(last["core_cropland"] / first["core_cropland"], 2),
            "all_cropland_2002_km2": first["all_cropland"],
            "all_cropland_2026_km2": last["all_cropland"],
            "all_cropland_added_km2": all_added,
            "all_cropland_mult": round(last["all_cropland"] / first["all_cropland"], 2),
            "soy_2002_km2": first["soy"],
            "soy_2026_km2": last["soy"],
            "soy_mult": round(last["soy"] / first["soy"], 2),
            "forest_2002_km2": first["forest"],
            "forest_2026_km2": last["forest"],
            "forest_delta_km2": forest_delta,
            "pasture_2002_km2": first["pasture"],
            "pasture_2026_km2": last["pasture"],
            "ratio_masked_to_core": round(masked_total / core_added, 2),
            "ratio_masked_to_all": round(masked_total / all_added, 2),
            "ratio_prodes_to_core": round(prodes_total / core_added, 2),
            "mb_agri_added_2002_2024_km2": round(
                float(mapbiomas["series"]["Agriculture"]["BR"]["2024"])
                - float(mapbiomas["series"]["Agriculture"]["BR"]["2002"]),
                1,
            ),
            "mb_forest_delta_2002_2024_km2": round(
                float(mapbiomas["series"]["Forest"]["BR"]["2024"])
                - float(mapbiomas["series"]["Forest"]["BR"]["2002"]),
                1,
            ),
            "conab_soy_2026_km2": round(float(conab["series"]["soy"]["BR"]["2026"]), 1),
        },
        "loss": {
            "monthly": monthly_series,
            "annual": loss_annual,
            "quarters": quarters,
        },
        "crops": crop_rows,
        "amazon": build_amazon_data(),
        "audit": {
            "scorecard": audit_table,
            "mt_soy": mt_soy_checks,
            "olofsson": build_scorecard_olofsson(),
        },
    }


def assemble_html() -> Path:
    """Inline page.css and page.js into page.html and write output/forest-furrow/site/index.html."""
    html = (BUILD / "page.html").read_text(encoding="utf-8")
    css = (BUILD / "page.css").read_text(encoding="utf-8")
    js = (BUILD / "page.js").read_text(encoding="utf-8")
    if "</script" in js:
        raise SystemExit("inline script contains a closing script tag")
    rendered = html.replace("/*__CSS__*/", css).replace("/*__JS__*/", js)
    out = SITE / "index.html"
    SITE.mkdir(parents=True, exist_ok=True)
    out.write_text(rendered, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    args = set(sys.argv[1:] if argv is None else argv)
    skip_images = "--html-only" in args
    if not skip_images:
        print("Rendering transparent-ground EVI frames and Rondônia closeups...")
        evi_meta, evi_src_size, ro_box = build_evi_images()
        print("Rendering 25 annual transparent-ground national land-use mosaics...")
        crop_meta = build_crop_maps()
    else:
        src = OUTPUT / "timelapse/frames/national/natural/2026-07_nb.png"
        with Image.open(src) as im:
            evi_src_size = im.size
        ro_box = _rondonia_crop_box(evi_src_size[1], evi_src_size[0])
        evi_h = round(evi_src_size[1] * (EVI_TARGET_W / evi_src_size[0]))
        ro_h = round((ro_box[3] - ro_box[1]) * (RO_TARGET_W / (ro_box[2] - ro_box[0])))
        evi_meta = {"national_size": [EVI_TARGET_W, evi_h], "rondonia_size": [RO_TARGET_W, ro_h]}
        sample_tif = OUTPUT / f"year-sweep/{YEARS[-1]}/brazil_class_mosaic_{YEARS[-1]}.tif"
        with rasterio.open(sample_tif) as ds:
            crop_h = round(CROP_TARGET_W * (ds.height / ds.width))
        crop_meta = {"crop_map_size": [CROP_TARGET_W, crop_h]}

    lens_count = copy_lens_images()
    print(f"Synced {lens_count} Landsat true-colour lens frames...")

    data = build_data()
    data["meta"].update(evi_meta)
    data["meta"].update(crop_meta)
    print("Projecting 27 state borders and regional labels...")
    data["maps"] = build_map_overlays(
        evi_src_size=evi_src_size,
        evi_target_size=tuple(evi_meta["national_size"]),
        ro_box=ro_box,
        ro_target_size=tuple(evi_meta["rondonia_size"]),
        crop_target_size=tuple(crop_meta["crop_map_size"]),
    )
    _write_json(ASSETS / "data.json", data)
    out = assemble_html()
    print(f"Built {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
