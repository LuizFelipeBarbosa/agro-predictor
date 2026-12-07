"""Frontier lenses: Landsat true colour (about 2001 / 2011 / 2025) plus classifier and PRODES layers.

Each lens is a 50 x 50 km square in the display (Albers) projection. Landsat is warped onto a
1000 x 1000 grid (50 m). Classifier codes (25 years) and PRODES codes are shipped at their
native resolution together with an affine matrix that maps their pixel grid onto the lens
grid (over 50 km both mappings are affine to well under a pixel; the residual is recorded).

Usage: 05_lenses.py [select|fetch|all]
"""

from __future__ import annotations

import gzip
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from PIL import Image
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASSETS, NY, RAW, WORK, load_grid, open_plane, read_json, write_json

from agro_predictor.timelapse.grid import BRAZIL_ALBERS_PROJ4

log = logging.getLogger("lenses")
ALBERS = CRS.from_proj4(BRAZIL_ALBERS_PROJ4)
SPHERE_R = 6371007.181
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"
HALF = 25_000.0
LENS_PX = 1000
EPOCHS = {
    "2001": {"range": "2000-05-01/2002-11-30", "platforms": ["landsat-5", "landsat-7"], "target": "2001-08-01", "before": "2003-05-31"},
    "2011": {"range": "2009-05-01/2011-11-30", "platforms": ["landsat-5"], "target": "2011-07-15"},
    "2025": {"range": "2024-05-01/2025-11-30", "platforms": ["landsat-8", "landsat-9"], "target": "2025-07-15"},
}  # fmt: skip
PRODES_TIF = (
    RAW / "prodes_amazonia_legal_2025_v20260408" / "prodes_amazonia_legal_2025_v20260408.tif"
)

# Candidate hotspots: (id, title, place line, guess lon/lat, search radius km, metric)
CANDIDATES = [
    (
        "rondonia",
        "Porto Velho's southern frontier",
        "Rondônia · Porto Velho and Buritis",
        (-63.4, -9.8),
        140,
        "loss",
    ),
    (
        "br163",
        "Along the soy highway",
        "Pará · BR-163 between Novo Progresso and Itaituba",
        (-55.4, -7.2),
        90,
        "loss",
    ),
    ("xingu_cattle", "Cattle country", "Pará · São Félix do Xingu", (-52.0, -6.7), 110, "loss"),
    (
        "sorriso",
        "Forest to soy",
        "Mato Grosso · Feliz Natal and Vera, north of Sorriso",
        (-55.7, -12.3),
        90,
        "crop",
    ),
    (
        "querencia",
        "Soy at the Xingu headwaters",
        "Mato Grosso · Querência",
        (-52.3, -12.4),
        90,
        "crop_forest",
    ),
    (
        "balsas",
        "Cerrado plateaus",
        "Tocantins and Maranhão · Campos Lindos and Balsas",
        (-46.4, -8.3),
        110,
        "crop",
    ),
    (
        "amacro",
        "The newest frontier",
        "Amazonas · southern Lábrea, in the AMACRO corridor",
        (-66.6, -9.6),
        85,
        "loss",
    ),
]


def http_json(url: str, payload: dict | None = None, tries: int = 6):
    for attempt in range(tries):
        try:
            data = None if payload is None else json.dumps(payload).encode()
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001 - network retries
            log.warning("retry %s (%s)", url, exc)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def lens_transform(cx: float, cy: float, px: float) -> Affine:
    return Affine(px, 0, cx - HALF, 0, -px, cy + HALF)


def select(params_cells: dict) -> list[dict]:
    """Move each candidate to the 50 km (2x2 cell) window that maximises its metric."""
    disp = read_json(WORK / "display.json")
    agg = np.load(WORK / "agg.npz")
    w25 = -(-disp["width"] // 20)
    h25 = -(-disp["height"] // 20)

    def plane(name):
        return agg[f"{name}|cell25"].sum(axis=1).reshape(h25, w25) * params_cells["px_km2"]

    loss, crop02, crop26 = plane("c_loss"), plane("c_crop02"), plane("c_crop26")
    forest02 = plane("c_forest02")
    gain = np.clip(crop26 - crop02, 0, None)
    metrics = {
        "loss": loss,
        "crop": gain,
        "crop_forest": gain * (forest02 > 0.25 * 625),  # crops next to standing forest
    }
    to_albers = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
    lenses = []
    for lid, title, place, (lon, lat), radius, metric in CANDIDATES:
        m = metrics[metric]
        s = m[:-1, :-1] + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]  # 50 km windows
        gx, gy = to_albers.transform(lon, lat)
        rows, cols = np.mgrid[0 : s.shape[0], 0 : s.shape[1]]
        cx = disp["x0"] + (cols + 1) * 25_000
        cy = disp["y0"] - (rows + 1) * 25_000
        near = np.hypot(cx - gx, cy - gy) <= radius * 1000
        r, c = np.unravel_index(np.argmax(np.where(near, s, -1)), s.shape)
        lenses.append({"id": lid, "title": title, "place": place, "metric": metric, "cx": float(cx[r, c]),
                       "cy": float(cy[r, c]), "score_km2": float(s[r, c]), "loss_km2": float((loss[r:r+2, c:c+2]).sum()),
                       "crop_gain_km2": float(gain[r:r+2, c:c+2].sum())})  # fmt: skip
        log.info("%s -> %.0f km2 %s", lid, s[r, c], metric)
    return lenses


def landsat_scene(lens: dict, epoch: str, token: str) -> dict | None:
    """Least-cloudy dry-season scene that covers the lens, screened on QA_PIXEL inside it."""
    from shapely.geometry import box, shape

    spec = EPOCHS[epoch]
    to_ll = Transformer.from_crs(ALBERS, "EPSG:4326", always_xy=True)
    xs = [lens["cx"] - HALF, lens["cx"] + HALF]
    ys = [lens["cy"] - HALF, lens["cy"] + HALF]
    corners = [to_ll.transform(x, y) for x in xs for y in ys]
    lons, lats = zip(*corners, strict=True)
    footprint = box(min(lons), min(lats), max(lons), max(lats))
    query = {
        "collections": ["landsat-c2-l2"],
        "intersects": footprint.__geo_interface__,
        "datetime": spec["range"],
        "query": {"eo:cloud_cover": {"lt": 40}, "platform": {"in": spec["platforms"]}},
        "limit": 100,
    }
    items = http_json(STAC, query)["features"]
    target = np.datetime64(spec["target"])
    usable = []
    for item in items:
        props = item["properties"]
        when = np.datetime64(props["datetime"][:10])
        if spec.get("before") and when >= np.datetime64(spec["before"]):
            continue
        if not 5 <= int(props["datetime"][5:7]) <= 10:
            continue
        usable.append(item)
    cands = []
    groups: dict = {}
    for item in usable:
        props = item["properties"]
        dist = abs((np.datetime64(props["datetime"][:10]) - target).astype(int)) % 365
        if shape(item["geometry"]).buffer(-0.02).contains(footprint):
            cands.append((props["eo:cloud_cover"] + dist / 40.0, [item]))
        groups.setdefault((props["datetime"][:10], props.get("landsat:wrs_path")), []).append(item)
    for group in groups.values():  # same overpass, adjacent rows: mosaic them
        if len(group) < 2:
            continue
        union = shape(group[0]["geometry"]).union(shape(group[1]["geometry"]))
        for extra in group[2:]:
            union = union.union(shape(extra["geometry"]))
        if union.buffer(-0.02).contains(footprint):
            props = group[0]["properties"]
            dist = abs((np.datetime64(props["datetime"][:10]) - target).astype(int)) % 365
            cloud = max(g["properties"]["eo:cloud_cover"] for g in group)
            cands.append(
                (
                    cloud + dist / 40.0 + 0.5,
                    sorted(group, key=lambda g: g["properties"]["eo:cloud_cover"]),
                )
            )
    cands.sort(key=lambda c: c[0])
    for _, chosen in cands[:14]:
        try:
            frac_bad = qa_bad_fraction(chosen, lens, token)
        except Exception as exc:  # noqa: BLE001
            log.warning("qa read failed %s: %s", chosen[0]["id"], exc)
            continue
        if frac_bad < 0.015:
            return {"items": chosen, "bad": frac_bad}
        log.info(
            "  %s %s rejected (%.1f%% cloud/fill)",
            lens["id"],
            "+".join(i["id"] for i in chosen),
            100 * frac_bad,
        )
    return None


def qa_bad_fraction(items: list, lens: dict, token: str) -> float:
    """Share of the lens without a clear observation, filling from each scene in turn."""
    lt = lens_transform(lens["cx"], lens["cy"], 250.0)
    have = np.zeros((200, 200), bool)
    bad = np.zeros((200, 200), bool)
    for item in items:
        href = item["assets"]["qa_pixel"]["href"] + "?" + token
        with rasterio.open(href) as src, WarpedVRT(src, crs=ALBERS, transform=lt, width=200, height=200,
                                                  resampling=Resampling.nearest, nodata=0) as vrt:  # fmt: skip
            qa = vrt.read(1)
        fill = (qa == 0) | ((qa & 1) > 0)
        cloud = (qa & ((1 << 1) | (1 << 3) | (1 << 4))) > 0
        new = ~have & ~fill
        bad[new] = cloud[new]
        have |= ~fill
    return float((~have | bad).mean())


def true_colour(items: list, lens: dict, token: str) -> np.ndarray:
    lt = lens_transform(lens["cx"], lens["cy"], 2 * HALF / LENS_PX)
    bands = []
    for name in ("red", "green", "blue"):
        acc = np.zeros((LENS_PX, LENS_PX), np.float32)
        for item in items:
            href = item["assets"][name]["href"] + "?" + token
            for attempt in range(4):  # remote COG reads occasionally fail mid-tile; retry
                try:
                    with rasterio.open(href) as src, WarpedVRT(src, crs=ALBERS, transform=lt, width=LENS_PX, height=LENS_PX,
                                                              resampling=Resampling.average, src_nodata=0, nodata=0) as vrt:  # fmt: skip
                        band = vrt.read(1).astype(np.float32)
                    break
                except rasterio.errors.RasterioIOError as exc:
                    log.warning("read retry %d %s: %s", attempt + 1, item["id"], exc)
                    time.sleep(5 * (attempt + 1))
            else:
                raise RuntimeError(f"could not read {item['id']} {name}")
            acc = np.where(acc == 0, band, acc)
        bands.append(acc)
    sr = [np.clip(b * 2.75e-5 - 0.2, 0, None) for b in bands]
    # One fixed stretch for every lens and epoch, so before/after differences are real.
    rgb = np.dstack([np.clip(b / 0.17, 0, 1) ** (1 / 1.55) for b in sr])
    return (rgb * 255 + 0.5).astype(np.uint8)


def local_affine(src_to_lens, src_shape, sample=24):
    """Least-squares affine from source pixel (col,row) to lens pixel coords; returns matrix, max residual."""
    h, w = src_shape
    rr, cc = np.mgrid[0 : h : complex(sample), 0 : w : complex(sample)]
    lx, ly = src_to_lens(cc.ravel(), rr.ravel())
    A = np.column_stack([cc.ravel(), rr.ravel(), np.ones(cc.size)])
    mx, *_ = np.linalg.lstsq(A, lx, rcond=None)
    my, *_ = np.linalg.lstsq(A, ly, rcond=None)
    res = np.hypot(A @ mx - lx, A @ my - ly).max()
    return [float(v) for v in (*mx, *my)], float(res)


def class_layers(lens: dict, out: Path) -> dict:
    """Native classifier codes (25 years) and decoded states for the lens bbox, plus the affine."""
    grid = load_grid()
    t = Affine(*grid["transform"])
    to_ll = Transformer.from_crs(ALBERS, "EPSG:4326", always_xy=True)
    to_alb = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
    xs = np.linspace(lens["cx"] - HALF, lens["cx"] + HALF, 21)
    ys = np.linspace(lens["cy"] - HALF, lens["cy"] + HALF, 21)
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = to_ll.transform(gx.ravel(), gy.ravel())
    sx = SPHERE_R * np.radians(lon) * np.cos(np.radians(lat))
    sy = SPHERE_R * np.radians(lat)
    col = (sx - t.c) / t.a
    row = (sy - t.f) / t.e
    c0, c1 = int(np.floor(col.min())) - 1, int(np.ceil(col.max())) + 1
    r0, r1 = int(np.floor(row.min())) - 1, int(np.ceil(row.max())) + 1
    stack = open_plane("stack.u8", count=NY)
    codes = np.asarray(stack[:, r0:r1, c0:c1])
    lens_px = 2 * HALF / LENS_PX

    def src_to_lens(c, r):
        x = t.c + (c0 + c + 0.5) * t.a  # pixel centres
        y = t.f + (r0 + r + 0.5) * t.e
        la = np.degrees(y / SPHERE_R)
        lo = np.degrees(x / (SPHERE_R * np.cos(np.radians(la))))
        ax, ay = to_alb.transform(lo, la)
        return (ax - (lens["cx"] - HALF)) / lens_px - 0.5, (
            (lens["cy"] + HALF) - ay
        ) / lens_px - 0.5

    affine, resid = local_affine(src_to_lens, codes.shape[1:])
    (out / "classes.bin").write_bytes(gzip.compress(codes.tobytes(), 9))
    # decoded (filtered) states for the same pixels
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from traj_core import decode

    ev = {k: np.asarray(open_plane(f"ev_{k}.u8")[r0:r1, c0:c1]).ravel()
          for k in ("sub", "llo", "lhi", "klo", "khi", "g", "path", "orig", "flags", "mode")}  # fmt: skip
    biome = np.asarray(open_plane("biome.u8")[r0:r1, c0:c1]).ravel()
    dec = decode(ev, biome == 1).reshape(NY, r1 - r0, c1 - c0)
    (out / "decoded.bin").write_bytes(gzip.compress(dec.tobytes(), 9))
    # per-year areas inside the lens square (pixels whose centre maps inside)
    lx, ly = src_to_lens(*np.meshgrid(np.arange(c1 - c0), np.arange(r1 - r0)))
    inside = (lx >= 0) & (lx < LENS_PX) & (ly >= 0) & (ly < LENS_PX)
    px_km2 = grid["pixel_km2"]
    series = {
        "forest": [float(((dec[i] == 1) & inside).sum() * px_km2) for i in range(NY)],
        "cleared": [float(((dec[i] == 5) & inside).sum() * px_km2) for i in range(NY)],
        "pasture_start": [float(((dec[i] == 4) & inside).sum() * px_km2) for i in range(NY)],
        "crop": [float(((dec[i] == 6) & inside).sum() * px_km2) for i in range(NY)],
        "savanna": [
            float((((dec[i] == 2) | (dec[i] == 3)) & inside).sum() * px_km2) for i in range(NY)
        ],
    }
    return {
        "classes": {"w": c1 - c0, "h": r1 - r0, "affine": affine, "residual_px": resid},
        "series": series,
    }


def prodes_layer(lens: dict, out: Path) -> dict:
    to_ll = Transformer.from_crs(ALBERS, "EPSG:4326", always_xy=True)
    to_alb = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
    xs = np.linspace(lens["cx"] - HALF, lens["cx"] + HALF, 21)
    ys = np.linspace(lens["cy"] - HALF, lens["cy"] + HALF, 21)
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = to_ll.transform(gx.ravel(), gy.ravel())
    lens_px = 2 * HALF / LENS_PX
    with rasterio.open(PRODES_TIF) as src:
        t = src.transform
        c0 = int(np.floor((min(lon) - t.c) / t.a)) - 2
        c1 = int(np.ceil((max(lon) - t.c) / t.a)) + 2
        r0 = int(np.floor((max(lat) - t.f) / t.e)) - 2
        r1 = int(np.ceil((min(lat) - t.f) / t.e)) + 2
        data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    data = data[::2, ::2]  # 60 m is plenty under a 50 m display grid

    def src_to_lens(c, r):
        lo = t.c + (c0 + 2 * c + 1.0) * t.a
        la = t.f + (r0 + 2 * r + 1.0) * t.e
        ax, ay = to_alb.transform(lo, la)
        return (ax - (lens["cx"] - HALF)) / lens_px - 0.5, (
            (lens["cy"] + HALF) - ay
        ) / lens_px - 0.5

    affine, resid = local_affine(src_to_lens, data.shape)
    (out / "prodes.bin").write_bytes(gzip.compress(np.ascontiguousarray(data).tobytes(), 9))
    return {
        "w": int(data.shape[1]),
        "h": int(data.shape[0]),
        "affine": affine,
        "residual_px": resid,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    grid = load_grid()
    if what in ("select", "all"):
        lenses = select({"px_km2": grid["pixel_km2"]})
        write_json(WORK / "lenses_selected.json", lenses)
    lenses = read_json(WORK / "lenses_selected.json")
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    if what in ("fetch", "all"):
        token = http_json(SAS)["token"]
        env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "6", "GDAL_HTTP_RETRY_DELAY": "3",
               "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".TIF,.tif", "VSI_CACHE": "TRUE"}  # fmt: skip
        manifest = []
        with rasterio.Env(**env):
            for lens in lenses:
                if only and lens["id"] not in only:
                    continue
                out = ASSETS / "lens" / lens["id"]
                out.mkdir(parents=True, exist_ok=True)
                entry = {**lens, "epochs": {}}
                for epoch in EPOCHS:
                    found = landsat_scene(lens, epoch, token)
                    if found is None:
                        log.warning("%s %s: no clear scene", lens["id"], epoch)
                        continue
                    items = found["items"]
                    rgb = true_colour(items, lens, token)
                    Image.fromarray(rgb, "RGB").save(
                        out / f"landsat_{epoch}.webp", "WEBP", quality=82, method=6
                    )
                    first = items[0]["properties"]
                    entry["epochs"][epoch] = {"scene": "+".join(i["id"] for i in items), "date": first["datetime"][:10],
                                              "platform": first["platform"], "bad_frac": found["bad"]}  # fmt: skip
                    log.info(
                        "%s %s %s (%.2f%% bad)",
                        lens["id"],
                        epoch,
                        entry["epochs"][epoch]["scene"],
                        100 * found["bad"],
                    )
                entry.update(class_layers(lens, out))
                entry["prodes"] = prodes_layer(lens, out)
                manifest.append(entry)
        prev = (
            {e["id"]: e for e in read_json(WORK / "lenses.json")}
            if (WORK / "lenses.json").exists()
            else {}
        )
        prev.update({e["id"]: e for e in manifest})
        write_json(WORK / "lenses.json", list(prev.values()))
    if what == "layers":  # recompute classifier/PRODES layers and series, keep the Landsat epochs
        entries = read_json(WORK / "lenses.json")
        for entry in entries:
            out = ASSETS / "lens" / entry["id"]
            entry.update(class_layers(entry, out))
            entry["prodes"] = prodes_layer(entry, out)
            log.info("layers %s", entry["id"])
        write_json(WORK / "lenses.json", entries)
        return 0
    if False:
        prev.update({e["id"]: e for e in manifest})
        write_json(WORK / "lenses.json", list(prev.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
