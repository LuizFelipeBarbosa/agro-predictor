"""Turn work/agg.npz (+ calibration, official series, lenses) into the page's JSON assets and gates.

Outputs: site/assets/data.json, munis.json, outlines.json, lenses.json, cells.json; work/gates.json
"""

from __future__ import annotations

import hashlib
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ASSETS, LA_UFS, NY, REPO, WORK, YEARS, read_json, write_json
from traj_core import ORIGINS, PATHWAYS

log = logging.getLogger("data")
GROUPS = ("unknown", "forest", "savanna", "wetland", "pasture at start", "cleared since 2002",
          "cropland", "water", "regrowth")  # fmt: skip
CODE_NAMES = ("nodata", "Cerrado", "Forest", "Pasture", "Planted_Forest", "Soybean", "Sugarcane", "Water",
              "Wetland", "Grassland", "Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet", "Rice", "Coffee",
              "Cotton", "Urban", "Bare")  # fmt: skip
RAW_GROUPS = {
    "forest": ["Forest"], "pasture": ["Pasture"], "savanna": ["Cerrado", "Grassland"], "wetland": ["Wetland"],
    "soy": ["Soybean", "Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet"],
    "cropland": ["Soybean", "Soy_Corn", "Soy_Cotton", "Soy_Fallow", "Soy_Millet", "Rice", "Cotton", "Coffee"],
    "sugarcane": ["Sugarcane"], "planted": ["Planted_Forest"], "urban": ["Urban"], "bare": ["Bare"], "water": ["Water"],
}  # fmt: skip
COMPARE = list(range(2005, 2025))


def r1(x, nd=0):
    return [round(float(v), nd) for v in x]


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")


class Agg:
    def __init__(self, path: Path, px_km2: float):
        self.z = np.load(path)
        self.px = px_km2

    def get(self, metric: str, kind: str) -> np.ndarray | None:
        key = f"{metric}|{kind}"
        return self.z[key] if key in self.z.files else None

    def region(self, kind: str, i: int) -> dict:
        px = self.px

        def series(metric):
            a = self.get(metric, kind)
            return None if a is None else a[i] * px

        out = {}
        for m in ("loss_forest", "loss_savanna", "loss_wetland", "loss_forest_pd", "crop_new"):
            s = series(m)
            if s is not None:
                out[m] = r1(s[:NY])
                out[m + "_undated"] = round(float(s[NY]), 0)
        s = series("regrowth")
        if s is not None:
            out["regrowth"] = r1(s[:NY])
        s = series("crop_new_by_origin")
        if s is not None:
            s = s.reshape(len(ORIGINS), NY + 1)
            out["crop_new_by_origin"] = {ORIGINS[o]: r1(s[o, :NY]) for o in range(1, len(ORIGINS))}
        snap = self.get("snap", kind)
        if snap is not None:
            sn = snap[i].reshape(NY, 9) * px
            out["snap"] = {GROUPS[g]: r1(sn[:, g]) for g in range(9)}
            out["area_km2"] = round(float(sn[0].sum()), 0)
        raw = self.get("raw", kind)
        if raw is not None:
            rw = raw[i].reshape(NY, 19) * px
            out["raw"] = {
                k: r1(rw[:, [CODE_NAMES.index(n) for n in names]].sum(1))
                for k, names in RAW_GROUPS.items()
            }
        for m, names in (("pathway", PATHWAYS), ("pathway_savanna", PATHWAYS), ("origin", ORIGINS)):
            a = self.get(m, kind)
            if a is not None:
                out[m] = {names[j]: round(float(a[i][j] * px), 0) for j in range(1, len(names))}
        for tag in ("forest", "savanna"):
            a = self.get(f"lag_exact_{tag}", kind)
            if a is not None:
                out[f"lag_exact_{tag}"] = r1(a[i] * px)
                out[f"lag_eligible_{tag}"] = round(
                    float(self.get(f"lag_eligible_{tag}", kind)[i][0] * px), 0
                )
        a = self.get("crop_snap_origin", kind)
        if a is not None:
            cs = a[i].reshape(NY, len(ORIGINS)) * px
            out["crop_snap_origin"] = {ORIGINS[o]: r1(cs[:, o]) for o in range(1, len(ORIGINS))}
        a = self.get("prodes_year", kind)
        if a is not None:
            out["prodes"] = {
                "by_year": r1(a[i] * px),
                "d2007": round(float(self.get("prodes_d2007", kind)[i][0] * px), 0),
                "forest_now": round(float(self.get("prodes_forest_now", kind)[i][0] * px), 0),
            }
        px_keys = ("px_prodes_cleared", "px_detected", "px_dated", "px_still_forest", "px_commission",
                   "px_events_on_old", "px_events_late")  # fmt: skip
        if self.get("px_detected", kind) is not None:
            out["pixel"] = {k[3:]: round(float(self.get(k, kind)[i][0] * px), 0) for k in px_keys}
        for y_a, y_b in zip((2002, 2008, 2014, 2020), (2008, 2014, 2020, 2026), strict=True):
            a = self.get(f"trans_{y_a}_{y_b}", kind)
            if a is not None:
                out.setdefault("transitions", {})[f"{y_a}-{y_b}"] = r1(a[i] * px)
        return out


def official() -> dict:
    prodes = read_json(REPO / "benchmarks" / "prodes_annual.json")
    conab = read_json(REPO / "benchmarks" / "conab_state_series.json")
    mb = read_json(REPO / "benchmarks" / "mapbiomas_state_series.json")
    soy = conab["series"]["soy"]
    keep_mb = (
        "Forest_Formation",
        "Pasture",
        "Soybean",
        "Agriculture",
        "Savanna_Formation",
        "Floodable_Forest",
    )
    mbs = {}
    for cls in keep_mb:
        series = mb["series"].get(cls)
        if series:
            mbs[cls] = {uf: series[uf] for uf in (*LA_UFS, "BR") if uf in series}
    return {
        "prodes_amazon": {uf: prodes["series"]["amazon"][uf] for uf in (*LA_UFS, "BR")},
        "prodes_cerrado": {uf: prodes["series"]["cerrado"].get(uf) for uf in ("MT", "TO", "MA") if prodes["series"]["cerrado"].get(uf)},
        "prodes_cerrado_note": f"biennial until {prodes.get('cerrado_biennial_until')}",
        "conab_soy": {uf: soy[uf] for uf in LA_UFS if uf in soy},
        "mapbiomas": mbs,
        "sources": {"prodes": prodes.get("source"), "conab": conab.get("source"), "mapbiomas": mb.get("source")},
    }  # fmt: skip


RIVERS = [  # label anchors along the channels (lon, lat)
    ("Amazonas", -57.6, -2.75), ("Solimões", -64.6, -3.55), ("Negro", -62.6, -1.35), ("Madeira", -60.9, -5.2),
    ("Tapajós", -55.85, -4.6), ("Xingu", -52.55, -4.9), ("Tocantins", -48.75, -6.9), ("Araguaia", -50.35, -11.6),
    ("Purus", -64.6, -6.75), ("Juruá", -68.2, -5.7), ("Branco", -61.3, 1.7),
]  # fmt: skip
TOWNS = [  # (name, lon, lat, min zoom)
    ("Manaus", -60.02, -3.10, 0), ("Belém", -48.50, -1.46, 0), ("Porto Velho", -63.90, -8.76, 0),
    ("Rio Branco", -67.81, -9.97, 0), ("Cuiabá", -56.10, -15.60, 0), ("Palmas", -48.33, -10.18, 0),
    ("Boa Vista", -60.67, 2.82, 0), ("Macapá", -51.07, 0.03, 0), ("São Luís", -44.30, -2.53, 0),
    ("Santarém", -54.71, -2.44, 1.6), ("Marabá", -49.13, -5.37, 1.6), ("Altamira", -52.21, -3.20, 1.6),
    ("Sinop", -55.50, -11.86, 1.6), ("Sorriso", -55.71, -12.55, 2.4), ("Novo Progresso", -55.38, -7.14, 2.4),
    ("São Félix do Xingu", -51.99, -6.64, 2.4), ("Lábrea", -64.80, -7.26, 2.4), ("Humaitá", -63.02, -7.51, 2.4),
    ("Imperatriz", -47.49, -5.53, 1.6), ("Balsas", -46.04, -7.53, 2.4), ("Ji-Paraná", -61.95, -10.88, 2.4),
    ("Alta Floresta", -56.09, -9.88, 2.4), ("Paragominas", -47.35, -2.99, 2.4), ("Vilhena", -60.15, -12.74, 2.4),
    ("Querência", -52.18, -12.60, 2.4),
]  # fmt: skip
BIOME_LABELS = [("Amazônia", -61.5, -5.6), ("Cerrado", -49.6, -13.6), ("Pantanal", -56.6, -17.0)]


def map_labels() -> list[dict]:
    """Label anchors in display units (1.25 km cells) for the map overlay."""
    import geopandas as gpd
    from pyproj import Transformer
    from shapely import make_valid

    from agro_predictor.roi import boundary_path, load_roi
    from agro_predictor.timelapse.grid import BRAZIL_ALBERS_PROJ4

    disp = read_json(WORK / "display.json")
    fwd = Transformer.from_crs("EPSG:4326", BRAZIL_ALBERS_PROJ4, always_xy=True)

    def to_disp(lon, lat):
        x, y = fwd.transform(lon, lat)
        return round((x - disp["x0"]) / disp["cell_m"], 1), round(
            (disp["y0"] - y) / disp["cell_m"], 1
        )

    la = gpd.read_file(
        next((WORK.parent / "raw" / "Limites_Amazonia_Legal_2024_shp").glob("*.shp"))
    ).to_crs("EPSG:4326")
    la_geom = make_valid(la.geometry.union_all())
    labels = []
    for uf in LA_UFS:
        g = make_valid(load_roi(boundary_path(uf)).geometry.union_all()).intersection(la_geom)
        p = g.representative_point()
        x, y = to_disp(p.x, p.y)
        labels.append({"kind": "state", "text": uf, "x": x, "y": y, "minZoom": 0})
    for name, lon, lat in BIOME_LABELS:
        x, y = to_disp(lon, lat)
        labels.append({"kind": "biome", "text": name, "x": x, "y": y, "minZoom": 0})
    for name, lon, lat in RIVERS:
        x, y = to_disp(lon, lat)
        labels.append({"kind": "river", "text": name, "x": x, "y": y, "minZoom": 1.5})
    for name, lon, lat, z in TOWNS:
        x, y = to_disp(lon, lat)
        labels.append({"kind": "town", "text": name, "x": x, "y": y, "minZoom": z})
    return labels


def muni_biomes(n_munis: int) -> np.ndarray:
    """Majority biome (1 Amazon, 2 Cerrado, 3 Pantanal) of each municipality's Legal-Amazon pixels."""
    from common import open_plane

    muni, biome, la = (
        open_plane("muni.u16", dtype=np.uint16),
        open_plane("biome.u8"),
        open_plane("la.u8"),
    )
    votes = np.zeros((n_munis + 1, 5), np.int64)
    for r0 in range(0, muni.shape[0], 1024):
        m = np.asarray(muni[r0 : r0 + 1024]).ravel().astype(np.int64)
        b = np.asarray(biome[r0 : r0 + 1024]).ravel().astype(np.int64)
        ok = (np.asarray(la[r0 : r0 + 1024]).ravel() == 1) & (m > 0)
        votes += np.bincount(m[ok] * 5 + b[ok], minlength=(n_munis + 1) * 5).reshape(-1, 5)
    return np.argmax(votes, axis=1)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def gates(data: dict, cal: dict, sens: dict) -> list[dict]:
    """The pre-registered publishing gates (plan, 'Verification gates'), in plain language."""
    off = data["official"]["prodes_amazon"]
    res = []

    def gate(name, value, ok, shown):
        res.append(
            {"gate": name, "value": value, "pass": None if ok is None else bool(ok), "shown": shown}
        )

    qa = read_json(WORK / "qa_stack.json")
    worst = max(abs(v["total_rel"]) for v in qa.values())
    gate(
        "The 25-year stack reproduces every state's mapped areas, all 225 state-years",
        worst,
        worst <= 0.002,
        "exact" if worst == 0 else f"{100 * worst:.2f}% off",
    )
    la = data["regions"]["la"]
    gate(
        "The Legal Amazon outline covers IBGE's official area (within 0.5%)",
        la["area_km2"],
        abs(la["area_km2"] / 5014107.875 - 1) <= 0.005,
        f"{la['area_km2']:,.0f} km², {100 * (la['area_km2'] / 5014107.875 - 1):+.1f}%",
    )
    reg = data["regions"]
    m = np.array(
        [
            sum(reg[f"state:{uf}"]["loss_forest_pd"][YEARS.index(y)] for uf in LA_UFS)
            for y in COMPARE
        ]
    )
    p = np.array([off["BR"][str(y)] for y in COMPARE], float)
    ratio = float(m.sum() / p.sum())
    gate(
        "Total clearing 2005-2024 is close to PRODES (0.75-1.33 times)",
        ratio,
        0.75 <= ratio <= 1.33,
        f"{ratio:.2f}×",
    )
    r = pearson(m, p)
    gate("Yearly clearing tracks PRODES (correlation 0.8 or more)", r, r >= 0.8, f"r = {r:.2f}")
    rd = pearson(np.diff(m), np.diff(p))
    gate(
        "Year-to-year changes track PRODES (correlation 0.4 or more)",
        rd,
        rd >= 0.4,
        f"r = {rd:.2f}",
    )
    early = np.mean(
        [m[COMPARE.index(y)] for y in (2005, 2006)]
        + [sum(reg[f"state:{uf}"]["loss_forest_pd"][YEARS.index(2004)] for uf in LA_UFS)]
    )
    mid = np.mean([m[COMPARE.index(y)] for y in (2010, 2011, 2012)])
    gate(
        "The post-2004 collapse shows up: 2010-12 at most half of 2004-06 (PRODES: 0.30)",
        float(mid / early),
        mid / early <= 0.5,
        f"{mid / early:.2f}",
    )
    ratios = m / p
    q = float(ratios.max() / np.median(ratios))
    gate(
        "No single year runs away: every year within 2 times the typical ratio",
        q,
        q <= 2,
        f"{q:.2f}×",
    )
    names = {"PA": "Pará", "MT": "Mato Grosso", "RO": "Rondônia", "AM": "Amazonas", "AC": "Acre"}
    for uf in ("PA", "MT", "RO", "AM", "AC"):
        mm = np.array([reg[f"state:{uf}"]["loss_forest_pd"][YEARS.index(y)] for y in COMPARE])
        pp = np.array([off[uf][str(y)] for y in COMPARE], float)
        rr = float(mm.sum() / pp.sum())
        gate(
            f"{names[uf]}: total within 0.6-1.6 times PRODES",
            rr,
            0.6 <= rr <= 1.6,
            f"{rr:.2f}×, r = {pearson(mm, pp):.2f}",
        )
    pix = la["pixel"]
    det = pix["detected"] / max(pix["prodes_cleared"], 1)
    gate(
        "Pixels PRODES shows at least half cleared since 2008 are detected (60% or more)",
        det,
        det >= 0.6,
        f"{100 * det:.0f}%",
    )
    dated = pix["dated"] / max(pix["detected"], 1)
    gate(
        "Detected clearings are dated within a year of PRODES (70% or more)",
        dated,
        dated >= 0.7,
        f"{100 * dated:.0f}%",
    )
    old = pix["events_on_old"] / max(pix["events_late"], 1)
    gate(
        "Share of the model's post-2008 clearings on land PRODES had cleared by 2007 (regrowth cleared again)",
        old,
        None,
        f"{100 * old:.0f}%",
    )
    plc = data["validation"]["placebo"]
    gate(
        "Remote forest stays quiet: under 0.03%/yr cleared more than 25 km from farmland",
        plc["rate_pct_per_year"],
        plc["rate_pct_per_year"] < 0.03,
        f"{plc['rate_pct_per_year']:.4f}%/yr",
    )
    labels = {"la_forest_loss_km2": ("Legal Amazon forest loss", lambda v: f"{v / 1000:.0f}k km²"),
              "share_new_crop_from_forest_since_2004": ("share of new cropland on forest cleared since 2004", lambda v: f"{100 * v:.0f}%"),
              "median_lag_years": ("median wait from clearing to first crop", lambda v: f"{v:.0f} years")}  # fmt: skip
    for key, (label, f) in labels.items():
        sp = sens["spread"][key]
        gate(
            f"Stable across the five best rule settings and both 2025/26 maps (within 20%): {label}",
            sp["rel_range"],
            sp["rel_range"] < 0.2,
            f"{f(sp['min'])} to {f(sp['max'])}",
        )
    return res


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    grid = read_json(WORK / "grid.json")
    agg = Agg(WORK / "agg.npz", grid["pixel_km2"])
    params = read_json(WORK / "params.json")
    cal = read_json(WORK / "calibration.json")
    sens = (
        read_json(WORK / "sensitivity.json")
        if (WORK / "sensitivity.json").exists()
        else {"rows": [], "spread": {}}
    )
    regions = {"la": agg.region("la", 0)}
    for i, name in ((1, "amazon"), (2, "cerrado"), (3, "pantanal")):
        regions[f"biome:{name}"] = agg.region("biome", i)
    for i, uf in enumerate(LA_UFS):
        regions[f"state:{uf}"] = agg.region("state", i)
        regions[f"whole:{uf}"] = agg.region("state_whole", i)
    prot_names = ("unprotected", "indigenous", "strict", "sustainable")
    for b, bname in enumerate(("amazon", "cerrado")):
        for j, pname in enumerate(prot_names):
            regions[f"protect:{bname}:{pname}"] = agg.region("protect", b * 4 + j)

    # placebo: 25 km cells with no anthropic land in them or their 8 neighbours at the start
    disp = read_json(WORK / "display.json")
    w25, h25 = -(-disp["width"] // 20), -(-disp["height"] // 20)
    anthro = agg.get("c_anthro02", "cell25")[:, 0].reshape(h25, w25)
    area = agg.get("c_area", "cell25")[:, 0].reshape(h25, w25)
    forest02 = agg.get("c_forest02", "cell25")[:, 0].reshape(h25, w25)
    loss = agg.get("c_loss", "cell25").reshape(h25, w25, NY)
    crop02 = agg.get("c_crop02", "cell25")[:, 0].reshape(h25, w25)
    crop26 = agg.get("c_crop26", "cell25")[:, 0].reshape(h25, w25)
    padded = np.pad(anthro, 1)
    neigh = sum(
        padded[1 + dy : 1 + dy + h25, 1 + dx : 1 + dx + w25]
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
    )
    remote = (neigh == 0) & (forest02 > 0.9 * area) & (area > 0)
    remote_loss = loss[remote][:, 1:24].sum()  # 2003-2025, excludes the provisional final year
    remote_forest = forest02[remote].sum()
    placebo = {"cells": int(remote.sum()), "forest_km2": round(float(remote_forest * grid["pixel_km2"]), 0),
               "loss_km2": round(float(remote_loss * grid["pixel_km2"]), 1),
               "rate_pct_per_year": float(100 * remote_loss / max(remote_forest, 1) / 23)}  # fmt: skip

    # 25 km grid for the bivariate map (only cells with Legal Amazon land)
    cells = []
    for r in range(h25):
        for c in range(w25):
            a = area[r, c]
            if a < 40:  # under ~2 km² of Legal Amazon pixels
                continue
            cells.append([r, c, round(float(a * grid["pixel_km2"]), 1), round(float(forest02[r, c] * grid["pixel_km2"]), 1),
                          round(float(loss[r, c].sum() * grid["pixel_km2"]), 1),
                          round(float(crop02[r, c] * grid["pixel_km2"]), 1), round(float(crop26[r, c] * grid["pixel_km2"]), 1)])  # fmt: skip

    data = {
        "meta": {
            "built": datetime.now(tz=UTC).date().isoformat(),
            "years": list(YEARS),
            "pixel_km2": grid["pixel_km2"],
            "params": params,
            "groups": GROUPS,
            "pathways": PATHWAYS,
            "origins": ORIGINS,
            "states": LA_UFS,
            "inputs": {
                "stack": file_hash(WORK / "stack.u8"),
                "prodes_raster": "prodes_amazonia_legal_2025_v20260408",
                "legal_amazon": "IBGE Limites_Amazonia_Legal_2024",
                "biomes": "IBGE Biomas 1:250.000 (2019)",
            },
        },
        "regions": regions,
        "official": official(),
        "calibration": {
            "best": {
                k: cal["results"][0][k]
                for k in ("params", "w", "k", "rpre", "lag", "objective", "scores")
            },
            "table": [
                {k: r[k] for k in ("params", "lag", "objective", "scores")} for r in cal["results"]
            ],
            "cal_states": ["PA", "MT", "RO"],
            "step": cal["step"],
        },
        "validation": {"placebo": placebo, "sensitivity": sens},
        "grid25": {"w": w25, "h": h25, "cell_km": 25, "cells": cells},
        "carpet": read_json(WORK / "carpet.json"),
    }
    data["gates"] = gates(data, cal, sens)
    write_json(ASSETS / "data.json", data, indent=None)
    write_json(WORK / "gates.json", data["gates"])
    for g in data["gates"]:
        log.info(
            "%s %-95s %s",
            {True: "PASS", False: "FAIL", None: "INFO"}[g["pass"]],
            g["gate"],
            g["shown"],
        )

    # municipalities
    munis = read_json(WORK / "munis.json")
    px = grid["pixel_km2"]
    lf = agg.get("loss_forest", "muni") * px
    cn = agg.get("crop_new", "muni") * px
    snap = agg.get("snap", "muni").reshape(len(munis), NY, 9) * px
    pw = agg.get("pathway", "muni") * px
    pr = agg.get("prodes_year", "muni") * px
    mb = muni_biomes(len(munis))
    out = []
    for i, m in enumerate(munis):
        la_area = float(snap[i, 0].sum())
        if la_area < 5:
            continue
        out.append({
            **m, "i": i + 1, "la_km2": round(la_area, 0), "biome": int(mb[i + 1]),
            "forest02": round(float(snap[i, 0, 1]), 0), "forest26": round(float(snap[i, -1, 1]), 0),
            "crop02": round(float(snap[i, 0, 6]), 0), "crop26": round(float(snap[i, -1, 6]), 0),
            "pasture02": round(float(snap[i, 0, 4]), 0),
            "loss": r1(lf[i, :NY]), "loss_total": round(float(lf[i].sum()), 0),
            "crop_new": r1(cn[i, :NY]), "crop_new_total": round(float(cn[i].sum()), 0),
            "path": {PATHWAYS[j]: round(float(pw[i, j]), 0) for j in range(1, len(PATHWAYS)) if pw[i, j] > 0},
            "prodes_0825": round(float(pr[i].sum()), 0),
        })  # fmt: skip
    write_json(ASSETS / "munis.json", out, indent=None)
    outlines = read_json(WORK / "outlines.json")
    outlines["labels"] = map_labels()
    write_json(ASSETS / "outlines.json", outlines, indent=None)
    write_json(ASSETS / "cells.json", read_json(WORK / "cells_meta.json"))
    if (WORK / "lenses.json").exists():
        write_json(ASSETS / "lenses.json", read_json(WORK / "lenses.json"))
    sizes = {p.name: p.stat().st_size for p in ASSETS.glob("*.json")}
    log.info("json sizes %s", sizes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
