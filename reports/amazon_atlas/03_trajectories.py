"""Calibrate the trajectory rules against PRODES, run them over the Legal Amazon, aggregate.

Usage: 03_trajectories.py [calibrate|run|sensitivity|all]

Outputs (work/):
  calibration.json/.md   parameter grid scored on PA/MT/RO, held-out states reported frozen
  ev_*.u8                per-pixel event planes (see traj_core.trajectories)
  agg.npz                every aggregate the page needs, keyed by metric and region kind
  carpet.json            sampled pixel histories for the trajectory carpet
  sensitivity.json       headline numbers across the top parameter sets and 2026 variants
"""

from __future__ import annotations

import logging
import sys
import time
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALL_UFS,
    CODE,
    LA_UFS,
    NY,
    REPO,
    WORK,
    YEARS,
    U,
    load_grid,
    open_plane,
    read_json,
    write_json,
)
from traj_core import (
    FL_FLOODPLAIN,
    FL_PROVISIONAL,
    FL_UNDATED,
    ORIG,
    ORIGINS,
    PATHWAYS,
    Params,
    decode,
    group_of,
    token_lut,
    trajectories,
)

log = logging.getLogger("traj")

CAL_STATES = ("PA", "MT", "RO")
PARAM_GRID = [
    Params(w, k, rp) for (w, k) in ((2, 2), (3, 2), (4, 3), (5, 4)) for rp in (0.7, 0.8, 0.9)
]
# The first grid's optimum sat on its strict edge, so it was extended once (still scored on PA/MT/RO only).
PARAM_GRID += [Params(6, 5, 0.9), Params(5, 4, 0.95), Params(6, 5, 0.95)]
SNAP_YEARS = (2002, 2008, 2014, 2020, 2026)
NG = 9  # decoded groups 0..8
NSLOT = NY + 1  # 25 years + one "undated" slot
COMPARE_YEARS = list(range(2005, 2025))
LA_SID = {ALL_UFS.index(uf) + 1: i for i, uf in enumerate(LA_UFS)}
RR_SID = ALL_UFS.index("RR") + 1


class Context:
    """Memory-mapped inputs plus the token tables."""

    def __init__(self):
        self.grid = load_grid()
        self.H, self.W = self.grid["height"], self.grid["width"]
        self.px_km2 = self.grid["pixel_km2"]
        self.stack = open_plane("stack.u8", count=NY)
        self.v2 = open_plane("v2_2026.u8")
        self.prov = open_plane("prov.u8")
        self.la = open_plane("la.u8")
        self.biome = open_plane("biome.u8")
        self.muni = open_plane("muni.u16", dtype=np.uint16)
        self.protect = open_plane("protect.u8")
        self.cell = open_plane("cell.i32", dtype=np.int32)
        pj = read_json(WORK / "prodes.json")
        self.prodes_cats = pj["categories"]
        self.prodes = open_plane("prodes.u8", count=len(self.prodes_cats))
        labels = read_json(WORK / "labels.json")
        self.lut, self.crop_tab, self.canned = token_lut(labels)
        self.lut_v2, crop_v2, _ = token_lut({**labels, "2026": labels["2026v2"]})
        self.crop_cons = self.crop_tab.copy()
        self.crop_cons[:, -1] &= crop_v2[:, -1]
        self.crop_v2only = self.crop_tab.copy()
        self.crop_v2only[:, -1] = crop_v2[:, -1]
        self.first_year = np.full(len(ALL_UFS) + 1, 9999, np.int16)
        for sid in range(1, len(ALL_UFS) + 1):
            ok = ~self.canned[sid]
            if ok.any():
                self.first_year[sid] = YEARS[int(np.argmax(ok))]
        disp = read_json(WORK / "display.json")
        self.disp_w = disp["width"]
        self.w25 = -(-disp["width"] // 20)
        self.n25 = self.w25 * -(-disp["height"] // 20)
        sid_to_la = np.full(len(ALL_UFS) + 1, -1, np.int16)
        for sid, i in LA_SID.items():
            sid_to_la[sid] = i
        self.sid_to_la = sid_to_la

    def chunk(self, r0: int, r1: int, step: int = 1, with_prodes: bool = False) -> dict | None:
        rows = slice(r0, r1, step)
        cols = slice(0, self.W, step)
        sid = np.asarray(self.prov[rows, cols]).ravel()
        la = np.asarray(self.la[rows, cols]).ravel()
        in_states = self.sid_to_la[sid] >= 0
        sel = np.nonzero((sid > 0) & ((la == 1) | in_states))[0]
        if sel.size == 0:
            return None
        codes = np.asarray(self.stack[:, rows, cols]).reshape(NY, -1)[:, sel]
        ch = {
            "r0": r0,
            "r1": r1,
            "step": step,
            "sel": sel,
            "codes": codes,
            "v2": np.asarray(self.v2[rows, cols]).ravel()[sel],
            "sid": sid[sel].astype(np.int64),
            "la": la[sel] == 1,
            "biome": np.asarray(self.biome[rows, cols]).ravel()[sel],
            "muni": np.asarray(self.muni[rows, cols]).ravel()[sel].astype(np.int64),
            "protect": np.asarray(self.protect[rows, cols]).ravel()[sel],
            "cell": np.asarray(self.cell[rows, cols]).ravel()[sel],
        }
        if with_prodes:
            ch["prodes"] = np.asarray(self.prodes[:, rows, cols]).reshape(
                len(self.prodes_cats), -1
            )[:, sel]
        return ch

    def tokens(self, ch: dict, mode26: str = "consensus") -> tuple[np.ndarray, np.ndarray]:
        t = np.arange(NY)[:, None]
        tok = self.lut[ch["sid"][None, :], t, ch["codes"]]
        tok_v2 = self.lut_v2[ch["sid"], NY - 1, ch["v2"]]
        if mode26 == "v2only":
            tok[-1] = tok_v2
            return tok, self.crop_v2only
        g1, g2 = group_of(tok[-1]), group_of(tok_v2)
        tok[-1] = np.where((g1 == g2) & (g1 > 0), tok[-1], U)
        return tok, self.crop_cons

    def run(self, ch: dict, params: Params, mode26: str = "consensus") -> dict:
        tok, crop_tab = self.tokens(ch, mode26)
        codes = ch["codes"]
        n_obs = np.maximum((codes > 0).sum(0), 1)
        water = (codes == CODE["Water"]).sum(0) / n_obs
        flood = ((codes == CODE["Water"]) | (codes == CODE["Wetland"])).sum(0) / n_obs
        b, sid = ch["biome"], ch["sid"]
        savanna_ok = (b == 2) | (b == 3) | (sid == RR_SID)
        ev = trajectories(
            tok, sid, savanna_ok, b == 1, water, flood, crop_tab, self.first_year, params
        )
        ev["tok"] = tok
        return ev


def prodes_domain(ch: dict, cats: list[str]) -> tuple[np.ndarray, dict]:
    """Per-pixel PRODES fractions; domain = forest at PRODES start or cleared since (not non-forest)."""
    pc = ch["prodes"].astype(np.float32)
    tot = pc.sum(0)
    idx = {name: i for i, name in enumerate(cats)}
    years = [idx[f"d{y}"] for y in range(2008, 2026)]
    cleared_0825 = pc[years].sum(0)
    forest_like = pc[idx["forest"]] + cleared_0825 + pc[idx["residual"]] + pc[idx["d2007"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = {
            "valid": tot >= 30,
            "forest_like": np.where(tot > 0, forest_like / tot, 0),
            "d2007": np.where(tot > 0, pc[idx["d2007"]] / tot, 0),
            "cleared_0825": np.where(tot > 0, cleared_0825 / tot, 0),
            "forest_now": np.where(tot > 0, pc[idx["forest"]] / tot, 0),
            "dom_year": 2008 + np.argmax(pc[years], axis=0),
            "year_counts": pc[years],
            "tot": tot,
        }
    return (frac["valid"] & (frac["forest_like"] >= 0.5)), frac


def spread(lo: np.ndarray, hi: np.ndarray, undated: np.ndarray):
    """Yield (year_slot, weight) pairs spreading each event evenly over [lo, hi]."""
    width = (hi.astype(np.int16) - lo.astype(np.int16) + 1).clip(1, None)
    for d in range(4):
        y = lo.astype(np.int16) + d
        ok = (d < width) & ~undated
        yield np.where(ok, y - YEARS[0], 0), np.where(ok, 1.0 / width, 0.0)
    yield np.full(lo.shape, NY, np.int16), np.where(undated, 1.0, 0.0)


class Acc:
    """Sparse-free accumulators: arrays keyed by (metric, region kind)."""

    def __init__(self):
        self.data: dict[tuple[str, str], np.ndarray] = {}

    def add(
        self,
        metric: str,
        kind: str,
        rid: np.ndarray,
        size: int,
        inner: int,
        sub: np.ndarray | int,
        w=None,
    ):
        ok = rid >= 0
        key = (metric, kind)
        flat = rid[ok].astype(np.int64) * inner + (sub[ok] if isinstance(sub, np.ndarray) else sub)
        weights = (
            None if w is None else (w[ok] if isinstance(w, np.ndarray) else np.full(ok.sum(), w))
        )
        counts = np.bincount(flat, weights=weights, minlength=size * inner)
        if key not in self.data:
            self.data[key] = np.zeros(size * inner, np.float64)
        self.data[key] += counts

    def save(self, path: Path, shapes: dict):
        out = {}
        for (metric, kind), arr in self.data.items():
            out[f"{metric}|{kind}"] = arr.reshape(shapes[kind], -1)
        np.savez_compressed(path, **out)


def region_ids(ctx: Context, ch: dict) -> dict:
    la = ch["la"]
    st = ctx.sid_to_la[ch["sid"]].astype(np.int64)
    prot = ch["protect"]
    pcat = np.where(prot & 1, 1, np.where(prot & 2, 2, np.where(prot & 4, 3, 0)))
    bmain = np.where(ch["biome"] == 1, 0, np.where(ch["biome"] == 2, 1, -1))
    cell = ch["cell"]
    c25 = np.where(cell >= 0, (cell // ctx.disp_w // 20) * ctx.w25 + (cell % ctx.disp_w) // 20, -1)
    return {
        "la": np.where(la, 0, -1),
        "biome": np.where(la, ch["biome"].astype(np.int64), -1),
        "state": np.where(la, st, -1),
        "state_whole": st,
        "protect": np.where(la & (bmain >= 0), bmain * 4 + pcat, -1),
        "muni": np.where(la & (ch["muni"] > 0), ch["muni"] - 1, -1),
        "cell25": np.where(la, c25, -1),
    }


KIND_SIZE = {"la": 1, "biome": 5, "state": 9, "state_whole": 9, "protect": 8, "muni": 773}


def accumulate(ctx: Context, ch: dict, ev: dict, acc: Acc, carpet: list, rng) -> None:
    rid = region_ids(ctx, ch)
    sizes = {**KIND_SIZE, "cell25": ctx.n25}
    sub, flags = ev["sub"], ev["flags"]
    llo, lhi = ev["llo"].astype(np.int16) + 2000, ev["lhi"].astype(np.int16) + 2000
    has_l = sub > 0
    undated = (flags & FL_UNDATED) > 0
    big = ("la", "biome", "state", "state_whole", "protect", "muni")
    main = ("la", "biome", "state", "state_whole", "protect")

    # loss by subtype, spread over the dating interval
    for code, name in ((1, "loss_forest"), (2, "loss_savanna"), (3, "loss_wetland")):
        m = has_l & (sub == code)
        if not m.any():
            continue
        for slot, w in spread(np.where(m, llo, 2002), np.where(m, lhi, 2002), undated):
            ww = np.where(m, w, 0.0)
            for kind in big:
                acc.add(name, kind, rid[kind], sizes[kind], NSLOT, slot, ww)
    # forest loss inside the PRODES domain (comparisons with PRODES)
    dom, frac = prodes_domain(ch, ctx.prodes_cats)
    m = has_l & (sub == 1) & dom & ((flags & FL_FLOODPLAIN) == 0)
    for slot, w in spread(np.where(m, llo, 2002), np.where(m, lhi, 2002), undated):
        ww = np.where(m, w, 0.0)
        for kind in ("la", "biome", "state", "state_whole"):
            acc.add("loss_forest_pd", kind, rid[kind], sizes[kind], NSLOT, slot, ww)

    # crop arrival by origin, spread over [klo, khi]
    klo_raw, khi_raw = ev["klo"], ev["khi"]
    has_k = (khi_raw > 0) & (khi_raw != 255)
    klo, khi = klo_raw.astype(np.int16) + 2000, khi_raw.astype(np.int16) + 2000
    k_undated = has_k & ((khi - klo + 1) > 3)
    orig = ev["orig"]
    for slot, w in spread(np.where(has_k, klo, 2002), np.where(has_k, khi, 2002), k_undated):
        ww = np.where(has_k, w, 0.0)
        for kind in big:
            acc.add("crop_new", kind, rid[kind], sizes[kind], NSLOT, slot, ww)
        for kind in ("la", "biome", "state"):
            acc.add(
                "crop_new_by_origin",
                kind,
                rid[kind],
                sizes[kind],
                len(ORIGINS) * NSLOT,
                orig.astype(np.int64) * NSLOT + slot,
                ww,
            )

    # regrowth year
    g = ev["g"]
    mg = g > 0
    for kind in main:
        acc.add(
            "regrowth",
            kind,
            np.where(mg, rid[kind], -1),
            sizes[kind],
            NSLOT,
            (g.astype(np.int64) + 2000 - 2002).clip(0, NY - 1),
        )

    # pathways (forest subtype) and origins
    mf = has_l & (sub == 1)
    for kind in big:
        acc.add(
            "pathway",
            kind,
            np.where(mf, rid[kind], -1),
            sizes[kind],
            len(PATHWAYS),
            ev["path"].astype(np.int64),
        )
        acc.add(
            "origin",
            kind,
            np.where(orig > 0, rid[kind], -1),
            sizes[kind],
            len(ORIGINS),
            orig.astype(np.int64),
        )
    ms = has_l & (sub == 2)
    for kind in ("la", "biome", "state"):
        acc.add(
            "pathway_savanna",
            kind,
            np.where(ms, rid[kind], -1),
            sizes[kind],
            len(PATHWAYS),
            ev["path"].astype(np.int64),
        )

    # lag (years) from clearing to crop, exact-dated events only
    exact = has_l & has_k & ((lhi - llo) == 0) & ((khi - klo) == 0) & (khi >= lhi) & (sub <= 2)
    lag = (khi - lhi).astype(np.int64).clip(0, NY - 1)
    eligible = has_l & has_k & (khi >= lhi) & (sub <= 2)
    for kind in ("la", "biome", "state"):
        for code, tag in ((1, "forest"), (2, "savanna")):
            acc.add(
                f"lag_exact_{tag}",
                kind,
                np.where(exact & (sub == code), rid[kind], -1),
                sizes[kind],
                NY,
                lag,
            )
            acc.add(
                f"lag_eligible_{tag}",
                kind,
                np.where(eligible & (sub == code), rid[kind], -1),
                sizes[kind],
                1,
                0,
            )

    # decoded snapshots: areas by group per year, transitions between snapshot years
    dec = decode(ev, ch["biome"] == 1)
    yidx = np.arange(NY)[:, None]
    for kind in big:
        r = rid[kind]
        ok = r >= 0
        flat = (r[None, :] * NY + yidx) * NG + dec
        counts = np.bincount(flat[:, ok].ravel(), minlength=sizes[kind] * NY * NG)
        key = ("snap", kind)
        acc.data[key] = acc.data.get(key, np.zeros(sizes[kind] * NY * NG)) + counts
    # cropland in each year split by what it replaced (matches the decoded cropland exactly)
    is_crop = dec == 6
    for kind in ("la", "biome", "state"):
        r = rid[kind]
        ok = (r >= 0)[None, :] & is_crop
        flat = (r[None, :] * NY + yidx) * len(ORIGINS) + orig[None, :].astype(np.int64)
        counts = np.bincount(flat[ok], minlength=sizes[kind] * NY * len(ORIGINS))
        key = ("crop_snap_origin", kind)
        acc.data[key] = acc.data.get(key, np.zeros(sizes[kind] * NY * len(ORIGINS))) + counts
    snap_idx = [YEARS.index(y) for y in SNAP_YEARS]
    for a, b in pairwise(snap_idx):
        for kind in ("la", "biome", "state"):
            acc.add(
                f"trans_{YEARS[a]}_{YEARS[b]}",
                kind,
                rid[kind],
                sizes[kind],
                NG * NG,
                dec[a].astype(np.int64) * NG + dec[b],
            )

    # raw class areas per year (transparency: what the classifier said before any rule)
    codes = ch["codes"]
    for kind in main:
        r = rid[kind]
        ok = r >= 0
        flat = (r[None, :] * NY + yidx) * 19 + codes
        counts = np.bincount(flat[:, ok].ravel(), minlength=sizes[kind] * NY * 19)
        key = ("raw", kind)
        acc.data[key] = acc.data.get(key, np.zeros(sizes[kind] * NY * 19)) + counts

    # grid cells: totals for the bivariate map and the placebo test
    c = rid["cell25"]
    start_forest = dec[0] == 1
    acc.add("c_area", "cell25", c, sizes["cell25"], 1, 0)
    acc.add("c_forest02", "cell25", np.where(start_forest, c, -1), sizes["cell25"], 1, 0)
    acc.add(
        "c_anthro02",
        "cell25",
        np.where((dec[0] == 4) | (dec[0] == 6), c, -1),
        sizes["cell25"],
        1,
        0,
    )
    acc.add("c_crop02", "cell25", np.where(dec[0] == 6, c, -1), sizes["cell25"], 1, 0)
    acc.add("c_crop26", "cell25", np.where(dec[-1] == 6, c, -1), sizes["cell25"], 1, 0)
    acc.add("c_cleared26", "cell25", np.where(dec[-1] == 5, c, -1), sizes["cell25"], 1, 0)
    acc.add(
        "c_loss",
        "cell25",
        np.where(mf, c, -1),
        sizes["cell25"],
        NY,
        (lhi.astype(np.int64) - 2002).clip(0, NY - 1),
    )

    # PRODES (official) areas per region from the 30 m raster, as fractions of each MODIS pixel
    valid = frac["valid"]
    for kind in ("la", "biome", "state", "protect", "muni"):
        r = np.where(valid, rid[kind], -1)
        acc.add("prodes_d2007", kind, r, sizes[kind], 1, 0, frac["d2007"])
        acc.add("prodes_forest_now", kind, r, sizes[kind], 1, 0, frac["forest_now"])
        yc = frac["year_counts"] / np.maximum(frac["tot"], 1)
        for i in range(yc.shape[0]):
            acc.add("prodes_year", kind, r, sizes[kind], 18, i, yc[i])

    # pixel-level agreement with PRODES (2008-2025 clearing)
    in_la_valid = ch["la"] & valid & ((flags & FL_FLOODPLAIN) == 0)
    pr_cleared = in_la_valid & (frac["cleared_0825"] >= 0.5)
    model_forest_loss = has_l & (sub == 1)
    det = pr_cleared & model_forest_loss & (lhi >= 2008)
    dated = det & (np.abs(lhi - frac["dom_year"]) <= 1)
    still_forest = in_la_valid & (frac["forest_now"] >= 0.9)
    commission = still_forest & model_forest_loss & (lhi >= 2009) & ((flags & FL_PROVISIONAL) == 0)
    on_old = in_la_valid & (frac["d2007"] >= 0.5) & model_forest_loss & (lhi >= 2009)
    any_late = in_la_valid & model_forest_loss & (lhi >= 2009)
    for name, mask in (("px_prodes_cleared", pr_cleared), ("px_detected", det), ("px_dated", dated),
                       ("px_still_forest", still_forest), ("px_commission", commission),
                       ("px_events_on_old", on_old), ("px_events_late", any_late)):  # fmt: skip
        for kind in ("la", "state"):
            acc.add(name, kind, np.where(mask, rid[kind], -1), sizes[kind], 1, 0)

    # carpet sample: raw tokens of cleared-forest pixels and of pasture-to-crop pixels
    pick = np.nonzero(mf & ch["la"] & (rng.random(mf.size) < 2.5e-4))[0]
    pick2 = np.nonzero(
        (orig == ORIG["anthropic at start"]) & ch["la"] & (rng.random(mf.size) < 6e-4)
    )[0]
    for i in np.concatenate([pick, pick2]):
        carpet.append({
            "t": "".join("UFWSPCR"[x] for x in ev["tok"][:, i]),
            "l": int(ev["lhi"][i]), "k": int(khi_raw[i]), "p": int(ev["path"][i]),
            "o": int(orig[i]), "b": int(ch["biome"][i]), "s": LA_UFS[ctx.sid_to_la[ch["sid"][i]]] if ctx.sid_to_la[ch["sid"][i]] >= 0 else "",
        })  # fmt: skip


def pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def nnls2(y, x1, x2) -> tuple[float, float]:
    """Non-negative least squares for y ~ a*x1 + b*x2 (two regressors, brute force)."""
    best = None
    X = np.column_stack([x1, x2])
    sol = np.linalg.lstsq(X, y, rcond=None)[0]
    cands = [sol] if (sol >= 0).all() else []
    for j in range(2):
        xj = X[:, j]
        coef = max(float(xj @ y / (xj @ xj)), 0.0)
        cands.append(np.array([coef, 0.0]) if j == 0 else np.array([0.0, coef]))
    for cand in cands:
        sse = float(((X @ cand - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, cand)
    return float(best[1][0]), float(best[1][1])


def prodes_official() -> dict:
    return read_json(REPO / "benchmarks" / "prodes_annual.json")["series"]["amazon"]


def score_states(series_by_state: dict, official: dict) -> dict:
    """Ratio, r (levels/diffs) at lag 0 and 1, NNLS weights, decline ratio per state."""
    out = {}
    for uf, model in series_by_state.items():
        m = np.array([model[YEARS.index(y)] for y in COMPARE_YEARS])
        p0 = np.array([official[uf][str(y)] for y in COMPARE_YEARS], float)
        p1 = np.array([official[uf][str(y - 1)] for y in COMPARE_YEARS], float)
        a, b = nnls2(m, p0, p1)
        ratio = float(m.sum() / p0.sum()) if p0.sum() else float("nan")
        early = np.mean([model[YEARS.index(y)] for y in (2004, 2005, 2006)])
        mid = np.mean([model[YEARS.index(y)] for y in (2010, 2011, 2012)])
        med = np.median(m / np.maximum(p0, 1))
        out[uf] = {
            "ratio": ratio,
            "r0": pearson(m, p0),
            "r1": pearson(m, p1),
            "r0_diff": pearson(np.diff(m), np.diff(p0)),
            "r1_diff": pearson(np.diff(m), np.diff(p1)),
            "nnls_a": a,
            "nnls_b": b,
            "decline": float(mid / early) if early else float("nan"),
            "max_year_ratio_over_median": float((m / np.maximum(p0, 1)).max() / med)
            if med
            else float("nan"),
        }
    return out


def chunks(ctx: Context, step: int, rows: int = 384):
    for r0 in range(0, ctx.H, rows):
        yield r0, min(r0 + rows, ctx.H)


def calibrate(ctx: Context) -> dict:
    """Score the parameter grid on a 1-in-9 systematic sample (every 3rd row and column)."""
    step = 3
    prepared = []
    for r0, r1 in chunks(ctx, step):
        ch = ctx.chunk(r0, r1, step, with_prodes=True)
        if ch is not None:
            dom, _ = prodes_domain(ch, ctx.prodes_cats)
            ch["dom"] = dom
            prepared.append(ch)
    log.info("calibration sample: %d px", sum(c["sel"].size for c in prepared))
    official = prodes_official()
    results = []
    for params in PARAM_GRID:
        t0 = time.time()
        per_state = defaultdict(lambda: np.zeros(NY))
        for ch in prepared:
            ev = ctx.run(ch, params)
            m = (ev["sub"] == 1) & ch["dom"] & ch["la"] & ((ev["flags"] & FL_FLOODPLAIN) == 0)
            undated = (ev["flags"] & FL_UNDATED) > 0
            llo = ev["llo"].astype(np.int16) + 2000
            lhi = ev["lhi"].astype(np.int16) + 2000
            st = ctx.sid_to_la[ch["sid"]]
            for slot, w in spread(llo, lhi, undated):
                for i, uf in enumerate(LA_UFS):
                    sel = m & (st == i) & (slot < NY)
                    per_state[uf] += np.bincount(slot[sel], weights=w[sel], minlength=NY)[:NY]
        scale = ctx.px_km2 * step * step
        series = {uf: (v * scale).tolist() for uf, v in per_state.items()}
        la_series = (np.sum([np.array(v) for v in series.values()], axis=0)).tolist()
        scores = score_states({**series, "BR": la_series}, official)
        cal = [scores[uf] for uf in CAL_STATES]
        lag = 1 if np.mean([s["r1"] for s in cal]) > np.mean([s["r0"] for s in cal]) else 0
        r_key = f"r{lag}"
        objective = float(np.mean([s[r_key] - abs(np.log(s["ratio"])) for s in cal]))
        results.append({"params": params.key(), "w": params.w, "k": params.k, "rpre": params.rpre,
                        "lag": lag, "objective": objective, "series": series, "scores": scores})  # fmt: skip
        log.info("%s objective %.3f (cal r%d %.2f/%.2f/%.2f ratio %.2f/%.2f/%.2f) %.0fs", params.key(), objective, lag,
                 *[s[r_key] for s in cal], *[s["ratio"] for s in cal], time.time() - t0)  # fmt: skip
    results.sort(key=lambda r: -r["objective"])
    write_json(
        WORK / "calibration.json",
        {"step": step, "compare_years": COMPARE_YEARS, "results": results},
    )
    write_calibration_md(results)
    return results[0]


def write_calibration_md(results: list[dict]) -> None:
    lines = ["# Calibration vs PRODES (Amazon, per state, 2005-2024)", "",
             "Tuned on PA, MT, RO; the other six states are held out. The 12-set grid was extended once with 3 stricter sets because its optimum sat on the edge. Model = forest-subtype loss inside the PRODES forest domain, floodplains excluded, spread over each event's dating interval; 1-in-9 systematic sample.", "",
             "| params | lag | objective | " + " | ".join(f"{uf} ratio / r" for uf in (*LA_UFS, "BR")) + " |",
             "|---|---|---|" + "---|" * (len(LA_UFS) + 1)]  # fmt: skip
    for res in results:
        lag = res["lag"]
        cells = [
            f"{res['scores'][uf]['ratio']:.2f} / {res['scores'][uf][f'r{lag}']:.2f}"
            for uf in (*LA_UFS, "BR")
        ]
        lines.append(
            f"| {res['params']} | {lag} | {res['objective']:.3f} | " + " | ".join(cells) + " |"
        )
    (WORK / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def full_run(ctx: Context, params: Params) -> None:
    planes = {name: np.memmap(WORK / f"ev_{name}.u8", dtype=np.uint8, mode="w+", shape=(ctx.H, ctx.W))
              for name in ("sub", "llo", "lhi", "klo", "khi", "g", "path", "orig", "flags", "mode")}  # fmt: skip
    acc = Acc()
    carpet: list = []
    rng = np.random.default_rng(7)
    t0 = time.time()
    for r0, r1 in chunks(ctx, 1, rows=192):
        ch = ctx.chunk(r0, r1, 1, with_prodes=True)
        if ch is None:
            continue
        ev = ctx.run(ch, params)
        for name, plane in planes.items():
            view = plane[r0:r1].reshape(-1)
            view[ch["sel"]] = ev[name]
        accumulate(ctx, ch, ev, acc, carpet, rng)
        if (r0 // 192) % 10 == 0:
            log.info("rows %d/%d (%.0fs)", r1, ctx.H, time.time() - t0)
    for plane in planes.values():
        plane.flush()
    shapes = {**KIND_SIZE, "cell25": ctx.n25}
    acc.save(WORK / "agg.npz", shapes)
    write_json(WORK / "carpet.json", carpet, indent=None)
    write_json(WORK / "params.json", {"w": params.w, "k": params.k, "rpre": params.rpre, "key": params.key(),
                                      "pathways": PATHWAYS, "origins": ORIGINS})  # fmt: skip
    log.info("full run done in %.0fs; carpet %d", time.time() - t0, len(carpet))


def headlines(ctx: Context, prepared: list, params: Params, mode26: str) -> dict:
    """Three headline numbers on the calibration sample."""
    loss = 0.0
    crop_new = 0.0
    crop_from_recent_forest = 0.0
    lags = []
    for ch in prepared:
        ev = ctx.run(ch, params, mode26)
        la = ch["la"]
        lhi = ev["lhi"].astype(np.int16) + 2000
        khi = ev["khi"].astype(np.int16)
        has_k = (khi > 0) & (khi != 255)
        loss += float(((ev["sub"] == 1) & la).sum())
        crop_new += float((has_k & la).sum())
        crop_from_recent_forest += float(
            (has_k & la & (ev["orig"] == ORIG["forest cleared"]) & (lhi >= 2004)).sum()
        )
        exact = (
            la
            & has_k
            & (ev["sub"] == 1)
            & (ev["llo"] == ev["lhi"])
            & (ev["klo"] == ev["khi"])
            & (khi + 2000 >= lhi)
        )
        lags.append((khi[exact] + 2000 - lhi[exact]).astype(np.int16))
    lag_all = np.concatenate(lags) if lags else np.zeros(1)
    scale = ctx.px_km2 * 9
    return {"la_forest_loss_km2": loss * scale, "share_new_crop_from_forest_since_2004": crop_from_recent_forest / max(crop_new, 1),
            "median_lag_years": float(np.median(lag_all)) if lag_all.size else float("nan")}  # fmt: skip


def sensitivity(ctx: Context) -> None:
    cal = read_json(WORK / "calibration.json")["results"]
    step = 3
    prepared = [c for r0, r1 in chunks(ctx, step) if (c := ctx.chunk(r0, r1, step)) is not None]
    rows = []
    for res in cal[:5]:
        params = Params(res["w"], res["k"], res["rpre"])
        rows.append(
            {
                "params": params.key(),
                "mode26": "consensus",
                **headlines(ctx, prepared, params, "consensus"),
            }
        )
        log.info("sensitivity %s", rows[-1])
    best = Params(cal[0]["w"], cal[0]["k"], cal[0]["rpre"])
    rows.append(
        {"params": best.key(), "mode26": "v2only", **headlines(ctx, prepared, best, "v2only")}
    )
    log.info("sensitivity %s", rows[-1])
    spreads = {}
    for key in ("la_forest_loss_km2", "share_new_crop_from_forest_since_2004", "median_lag_years"):
        vals = np.array([r[key] for r in rows], float)
        spreads[key] = {
            "min": float(vals.min()),
            "max": float(vals.max()),
            "rel_range": float((vals.max() - vals.min()) / max(abs(vals[0]), 1e-9)),
        }
    write_json(WORK / "sensitivity.json", {"rows": rows, "spread": spreads})


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    ctx = Context()
    if what in ("calibrate", "all"):
        best = calibrate(ctx)
        log.info("best params %s", best["params"])
    if what in ("run", "all"):
        res = read_json(WORK / "calibration.json")["results"][0]
        full_run(ctx, Params(res["w"], res["k"], res["rpre"]))
    if what in ("sensitivity", "all"):
        sensitivity(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
