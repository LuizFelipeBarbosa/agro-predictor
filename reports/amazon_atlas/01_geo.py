"""Put the Legal Amazon, biomes, municipalities and protected land on the stack's grid.

Needs work/grid.json from 02_stack. Outputs (work/):
  la.u8          1 inside the official IBGE Legal Amazon polygon
  biome.u8       1 Amazon, 2 Cerrado, 3 Pantanal, 4 other
  muni.u16       1 + row index into munis.json
  protect.u8     bit 1 Indigenous land, bit 2 strict-protection unit, bit 4 sustainable-use unit
  cell.i32       display-cell index (row * width + col) of each pixel centre, -1 outside
  display.json   the 1.25 km Albers display grid (5x5 blocks of brazil_albers_250m_v1)
  munis.json     municipality table (code, name, UF, areas, seat)
  outlines.json  simplified outlines in display-pixel coordinates
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine
from pyproj import CRS, Transformer
from rasterio import features
from shapely import affinity, make_valid
from shapely.geometry import LineString, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LA_UFS, RAW, WORK, load_grid, write_json

from agro_predictor.roi import boundary_path, load_roi
from agro_predictor.timelapse.grid import BRAZIL_ALBERS_PROJ4

log = logging.getLogger("geo")

ALBERS = CRS.from_proj4(BRAZIL_ALBERS_PROJ4)
ALBERS_ORIGIN = (-2183250.0, 1908000.0)  # brazil_albers_250m_v1 upper-left corner
CELL_M = 1250.0
SPHERE_R = 6371007.181
BIOME_CODE = {"Amazônia": 1, "Cerrado": 2, "Pantanal": 3}


def read(path: str, crs) -> gpd.GeoDataFrame:
    return gpd.read_file(RAW / path).to_crs(crs)


def burn(shapes, grid, dtype=np.uint8) -> np.ndarray:
    return features.rasterize(
        shapes,
        out_shape=(grid["height"], grid["width"]),
        transform=Affine(*grid["transform"]),
        all_touched=False,
        dtype=dtype,
    )


def display_grid(la_albers) -> dict:
    """1.25 km cells aligned to 5x5 blocks of the 250 m Albers time-lapse grid."""
    minx, miny, maxx, maxy = la_albers.bounds
    x0, y0 = ALBERS_ORIGIN
    col0 = int(np.floor((minx - x0) / CELL_M)) - 8
    col1 = int(np.ceil((maxx - x0) / CELL_M)) + 8
    row0 = int(np.floor((y0 - maxy) / CELL_M)) - 8
    row1 = int(np.ceil((y0 - miny) / CELL_M)) + 8
    return {
        "crs_proj4": BRAZIL_ALBERS_PROJ4,
        "cell_m": CELL_M,
        "x0": x0 + col0 * CELL_M,
        "y0": y0 - row0 * CELL_M,
        "width": col1 - col0,
        "height": row1 - row0,
        "albers250_col0": col0 * 5,
        "albers250_row0": row0 * 5,
    }


def cell_index(grid: dict, disp: dict) -> np.ndarray:
    """Display-cell index of every window pixel centre (exact inverse sinusoidal, then Albers)."""
    t = Affine(*grid["transform"])
    to_albers = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True)
    out = np.memmap(
        WORK / "cell.i32", dtype=np.int32, mode="w+", shape=(grid["height"], grid["width"])
    )
    xs = t.c + (np.arange(grid["width"]) + 0.5) * t.a
    for r0 in range(0, grid["height"], 512):
        r1 = min(r0 + 512, grid["height"])
        ys = t.f + (np.arange(r0, r1) + 0.5) * t.e
        lat = np.degrees(ys / SPHERE_R)[:, None]
        lon = np.degrees(xs[None, :] / (SPHERE_R * np.cos(np.radians(lat))))
        lat = np.broadcast_to(lat, lon.shape)
        ax, ay = to_albers.transform(lon.ravel(), lat.ravel())
        col = np.floor((ax - disp["x0"]) / CELL_M).astype(np.int64)
        row = np.floor((disp["y0"] - ay) / CELL_M).astype(np.int64)
        ok = (col >= 0) & (col < disp["width"]) & (row >= 0) & (row < disp["height"])
        idx = np.where(ok, row * disp["width"] + col, -1).astype(np.int32)
        out[r0:r1] = idx.reshape(r1 - r0, grid["width"])
    out.flush()
    return out


def to_display_paths(geoms, disp: dict, tolerance_px: float = 0.45) -> list[str]:
    """Albers geometries -> SVG path strings in display-pixel coordinates."""
    m = [1 / CELL_M, 0, 0, -1 / CELL_M, -disp["x0"] / CELL_M, disp["y0"] / CELL_M]

    def parts(g):
        if isinstance(g, Polygon):
            for ring in [g.exterior, *g.interiors]:
                coords = np.asarray(ring.coords)
                if len(coords) >= 4:
                    yield "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in coords[:-1]) + "Z"
        elif isinstance(g, LineString):
            coords = np.asarray(g.coords)
            if len(coords) >= 2:
                yield "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        elif hasattr(g, "geoms"):  # Multi* and GeometryCollection
            for sub in g.geoms:
                yield from parts(sub)

    paths = []
    for geom in geoms:
        g = affinity.affine_transform(geom, m).simplify(tolerance_px, preserve_topology=True)
        paths.append("" if g.is_empty else "".join(parts(g)))
    return paths


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    grid = load_grid()
    crs = CRS.from_wkt(grid["crs_wkt"])

    outlines_only = "--outlines-only" in sys.argv
    la = read("Limites_Amazonia_Legal_2024_shp/Limites_Amazonia_Legal_2024.shp", crs)
    biomes = read("Biomas_250mil/lm_bioma_250.shp", crs)
    biomes["geometry"] = biomes.geometry.apply(make_valid)
    if not outlines_only:
        burn([(la.geometry.union_all(), 1)], grid).tofile(WORK / "la.u8")
        log.info("legal amazon burned")
        shapes = [
            (geom, BIOME_CODE.get(name, 4))
            for geom, name in zip(biomes.geometry, biomes["Bioma"], strict=True)
        ]
        burn(shapes, grid).tofile(WORK / "biome.u8")
        log.info("biomes burned")

    munis = read("Mun_Amazonia_Legal_2024_shp/Amazonia_Legal_Municipios_2024.shp", crs)
    munis = munis.sort_values("CD_MUN").reset_index(drop=True)
    if not outlines_only:
        burn([(g, i + 1) for i, g in enumerate(munis.geometry)], grid, dtype=np.uint16).tofile(
            WORK / "muni.u16"
        )
    seats = gpd.read_file(
        RAW / "Sedes_Mun_Amazonia_Legal_2024_shp/Sedes_Mun_Amazonia_Legal_2024.shp"
    )
    seat = {str(r.CD_MUN): (float(r.LNG_SEDE), float(r.LAT_SEDE)) for r in seats.itertuples()}
    table = [
        {
            "code": str(r.CD_MUN),
            "name": r.NM_MUN,
            "uf": r.SIGLA_UF,
            "area_km2": float(r.AREA_TOT),
            "area_in_la_km2": float(r.AREA_INT),
            "seat": seat.get(str(r.CD_MUN)),
        }
        for r in munis.itertuples()
    ]
    write_json(WORK / "munis.json", table, indent=None)
    log.info("municipalities burned (%d)", len(table))

    ti = read("indigenous_area_legal_amazon/indigenous_area_legal_amazon.shp", crs)
    uc = read("conservation_units_legal_amazon/conservation_units_legal_amazon.shp", crs)
    if not outlines_only:
        protect = burn([(g, 1) for g in ti.geometry], grid)
        protect |= burn(
            [(g, 2) for g, grp in zip(uc.geometry, uc["grupo"], strict=True) if grp == "PI"], grid
        )
        protect |= burn(
            [(g, 4) for g, grp in zip(uc.geometry, uc["grupo"], strict=True) if grp != "PI"], grid
        )
        protect.tofile(WORK / "protect.u8")
        log.info("protected land burned (TI %d, UC %d)", len(ti), len(uc))

    la_albers = make_valid(la.to_crs(ALBERS).geometry.union_all())
    disp = display_grid(la_albers)
    if not outlines_only:
        write_json(WORK / "display.json", disp)
        log.info("display grid %d x %d cells", disp["width"], disp["height"])
        cell_index(grid, disp)
        log.info("cell index done")

    states = {
        uf: make_valid(load_roi(boundary_path(uf)).to_crs(ALBERS).geometry.union_all())
        for uf in LA_UFS
    }
    biomes_a = biomes.to_crs(ALBERS)
    biomes_a["geometry"] = biomes_a.geometry.apply(make_valid)
    biome_la = {
        name: geom.intersection(la_albers)
        for name, geom in zip(biomes_a["Bioma"], biomes_a.geometry, strict=True)
        if name in BIOME_CODE
    }
    amazon_edge = biome_la["Amazônia"].boundary.intersection(la_albers.buffer(-2000))
    outlines = {
        "legal_amazon": to_display_paths([la_albers], disp)[0],
        "states": dict(
            zip(
                LA_UFS,
                to_display_paths([states[uf].intersection(la_albers) for uf in LA_UFS], disp),
                strict=True,
            )
        ),
        "biome_edge": to_display_paths([amazon_edge], disp)[0],
        "indigenous": "".join(
            to_display_paths([make_valid(g) for g in ti.to_crs(ALBERS).geometry], disp, 1.1)
        ),
        "conservation": "".join(
            to_display_paths([make_valid(g) for g in uc.to_crs(ALBERS).geometry], disp, 1.1)
        ),
    }
    write_json(WORK / "outlines.json", outlines, indent=None)
    log.info("outlines written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
