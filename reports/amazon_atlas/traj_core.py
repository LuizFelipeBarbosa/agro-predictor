"""Per-pixel land-use trajectories over the 25 crop years (vectorised over pixel columns).

Arrays are (T, N): T = 25 crop years, N pixels. Tokens come from common.U/F/W/S/P/C/R.
Unknown (U) observations are dropped from each pixel's sequence before any rule runs, so a
masked state-year or a commission-prone class never starts or confirms an event; event
dates are intervals [lo, hi] spanning any dropped years.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from common import ALL_UFS, CODE, NY, YEARS, C, F, P, R, S, U, W

YEAR_ARR = np.array(YEARS, dtype=np.int16)

# Pathway codes for forest cleared since the record began.
PATHWAYS = (
    "none", "direct to crop", "crop via pasture", "crop, timing uncertain", "pasture",
    "other use", "regrew", "provisional", "unstable", "inconsistent",
)  # fmt: skip
PATH = {name: i for i, name in enumerate(PATHWAYS)}
# Origin codes for cropland that appeared during the record.
ORIGINS = ("none", "forest cleared", "savanna cleared", "wetland cleared",
           "anthropic at start", "unresolved", "crop at start")  # fmt: skip
ORIG = {name: i for i, name in enumerate(ORIGINS)}
SUBTYPES = ("none", "forest", "savanna", "wetland")
# Flag bits.
FL_PROVISIONAL, FL_EDGE, FL_UNDATED, FL_UNSTABLE = 1, 2, 4, 8
FL_FLOODPLAIN, FL_WATER, FL_RECLEARED, FL_K_PROVISIONAL = 16, 32, 64, 128


@dataclass(frozen=True)
class Params:
    w: int = 4  # post-onset window (valid observations)
    k: int = 3  # anthropic observations required in the window
    rpre: float = 0.8  # share of natural observations required before onset

    @property
    def r(self) -> float:
        return self.k / self.w

    def key(self) -> str:
        return f"w{self.w}k{self.k}r{round(self.rpre * 100)}"


def token_lut(labels: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LUTs indexed [sid, year, code] -> token, plus crop-modelled and canned tables [sid, year].

    labels is work/labels.json; year keys "2002".."2026" (2026 = v1 base runs).
    """
    nsid = len(ALL_UFS) + 1
    lut = np.zeros((nsid, NY, 256), dtype=np.uint8)
    crop = np.zeros((nsid, NY), dtype=bool)
    canned = np.zeros((nsid, NY), dtype=bool)
    base = np.zeros(256, dtype=np.uint8)
    base[CODE["Forest"]] = F
    base[CODE["Wetland"]] = W
    base[[CODE["Cerrado"], CODE["Grassland"]]] = S
    base[CODE["Pasture"]] = P
    for name in (
        "Soybean",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
        "Rice",
        "Cotton",
        "Coffee",
    ):
        base[CODE[name]] = C
    base[CODE["Urban"]] = R
    # Sugarcane, Planted_Forest, Bare, Water and nodata stay U (0).
    for t, year in enumerate(YEARS):
        for uf, info in labels[str(year)].items():
            sid = ALL_UFS.index(uf) + 1
            canned[sid, t] = info["canned"]
            crop[sid, t] = info["crop"] and not info["canned"]
            if not info["canned"]:
                lut[sid, t] = base
    return lut, crop, canned


def group_of(tok: np.ndarray) -> np.ndarray:
    """0 unknown, 1 natural, 2 anthropic non-crop, 3 crop."""
    g = np.zeros(256, dtype=np.uint8)
    g[[F, W, S]] = 1
    g[[P, R]] = 2
    g[C] = 3
    return g[tok]


def compact(valid: np.ndarray, *planes: np.ndarray):
    """Move valid observations to the front of each column, preserving time order."""
    order = np.argsort(~valid, axis=0, kind="stable")
    n = valid.sum(axis=0)
    return n, [np.take_along_axis(p, order, axis=0) for p in planes]


def onset(is_x, n, yr, kpre, rpre, w, k, r):
    """First observation j that starts a persistent run of X.

    Requires at least kpre (and a share rpre of) non-X observations before j, and at least
    min(k, win) (and a share r) of X among the next win = min(w, n - j) observations, with
    win >= 2. Returns (found, j, lo, hi, truncated): the date is the interval between the last
    non-X observation and j; truncated marks a window cut short by the end of the record.
    """
    T, N = is_x.shape
    t = np.arange(T)[:, None]
    ar = np.arange(N)
    live = t < n[None, :]
    x = is_x & live
    cx = np.vstack([np.zeros((1, N), np.int16), np.cumsum(x, axis=0, dtype=np.int16)])
    pre_other = t - cx[:-1]
    win = np.minimum(w, n[None, :] - t)
    post = np.take_along_axis(cx, np.clip(t + win, 0, T), axis=0) - cx[:-1]
    ok = (
        x
        & (win >= 2)
        & (pre_other >= kpre[None, :])
        & (pre_other >= rpre * t)
        & (post >= np.minimum(k, win))
        & (post >= r * win)
    )
    found = ok.any(axis=0)
    j = ok.argmax(axis=0)
    hi = yr[j, ar]
    prev = yr[np.maximum(j - 1, 0), ar]
    lo = np.where(j > 0, prev + 1, hi)
    truncated = win[j, ar] < w
    return found, j, lo.astype(np.int16), hi.astype(np.int16), truncated


def trajectories(
    tok, sid, savanna_ok, amazon_biome, water_frac, flood_frac, crop_tab, first_year, params
):
    """Run every rule for one chunk. tok is (T, N) uint8 tokens (2026 already consensus)."""
    T, N = tok.shape
    ar = np.arange(N)
    tok = tok.copy()
    tok[(tok == S) & ~savanna_ok[None, :]] = U
    years = np.broadcast_to(YEAR_ARR[:, None], (T, N))

    # --- loss: natural -> persistent anthropic
    valid = tok != U
    is_a = (tok == P) | (tok == C) | (tok == R)
    n, (a_c, tok_c, yr_c) = compact(valid, is_a, tok, years)
    yr_c = np.where(np.arange(T)[:, None] < n[None, :], yr_c, 9999)
    kpre = np.where(yr_c[0] == first_year[sid], 1, 2).astype(np.int16)
    has_l, jl, l_lo, l_hi, _l_trunc = onset(
        a_c, n, yr_c, kpre, params.rpre, params.w, params.k, params.r
    )
    has_l &= n >= 3

    t = np.arange(T)[:, None]
    before = t < jl[None, :]
    live = t < n[None, :]
    n_f = ((tok_c == F) & before).sum(0)
    n_w = ((tok_c == W) & before).sum(0)
    n_s = ((tok_c == S) & before).sum(0)
    n_f = np.where(amazon_biome, n_f + n_w, n_f)
    n_w = np.where(amazon_biome, 0, n_w)
    subtype = np.where(has_l, 1 + np.argmax(np.stack([n_f, n_s, n_w]), axis=0), 0).astype(np.uint8)

    # regrowth: a natural run of >= 3 observations starting >= 2 after onset
    nat = (~a_c) & live
    run3 = nat[:-2] & nat[1:-1] & nat[2:]
    cand = run3 & (np.arange(T - 2)[:, None] >= (jl + 2)[None, :])
    has_g = has_l & cand.any(0)
    jg = cand.argmax(0)
    g_year = np.where(has_g, yr_c[jg, ar], 0)
    last = np.maximum(n - 1, 0)
    ends_natural = nat[last, ar]
    regrew = has_g & ends_natural
    recleared = has_g & ~ends_natural

    switches = ((a_c[1:] != a_c[:-1]) & live[1:]).sum(0)
    unstable = has_l & (switches >= 4)

    # --- crop arrival on crop-modelled evidence only
    tc = np.arange(T)
    cropmodel = crop_tab[sid[None, :], tc[:, None]]
    c_yes = tok == C
    c_no = (tok != U) & ~c_yes & (cropmodel | (tok == F))
    nc, (cc_c, cyr_c) = compact(c_yes | c_no, c_yes, years)
    cyr_c = np.where(np.arange(T)[:, None] < nc[None, :], cyr_c, 9999)
    first3 = (cc_c[:3] & (np.arange(3)[:, None] < nc[None, :])).sum(0)
    starts_crop = (first3 >= 2) & (nc >= 3) & cc_c[0]
    # Cropland "at start" only if its first crop evidence is also the start of its state's record;
    # a field first seen later (no crop class before, e.g. Para before 2006) arrived at an unknown
    # time between the record start and that first sighting.
    early = cyr_c[0] <= first_year[sid] + 1
    crop_start = starts_crop & early
    late_seen = starts_crop & ~early
    has_k, _jk, k_lo, k_hi, k_trunc = onset(cc_c, nc, cyr_c, np.ones(N, np.int16), 0.5, 3, 2, 0.66)
    has_k = (has_k & ~starts_crop) | late_seen
    k_lo = np.where(late_seen, first_year[sid], k_lo).astype(np.int16)
    k_hi = np.where(late_seen, cyr_c[0], k_hi).astype(np.int16)
    k_trunc = np.where(late_seen, False, k_trunc)
    # crop "at start" of the crop record that follows a clearing is really a post-clearing arrival
    late_start = crop_start & has_l
    first_c_after = np.where(cc_c & (cyr_c >= l_hi[None, :]), cyr_c, 9999).min(0)
    has_k |= late_start & (first_c_after < 9999)
    k_lo = np.where(late_start, l_lo, k_lo)
    k_hi = np.where(late_start, first_c_after, k_hi)
    crop_start &= ~late_start
    k_lo = np.where(has_k & has_l, np.maximum(k_lo, l_lo), k_lo)

    # --- pathway for cleared natural land (forest subtype reported on the page)
    l_width = l_hi - l_lo + 1
    undated = has_l & (l_width > 3)
    provisional = has_l & (l_hi >= 2025)
    edge = has_l & (jl == 1)
    k_ok = has_k & (k_hi >= l_lo)
    post = (t >= jl[None, :]) & live
    p_share = ((tok_c == P) & post).sum(0) / np.maximum(post.sum(0), 1)
    p_between = ((tok_c == P) & (yr_c >= l_hi[None, :]) & (yr_c < k_lo[None, :]) & live).any(0)
    path = np.zeros(N, np.uint8)
    path = np.where(has_l & ~k_ok & (p_share >= 0.5), PATH["pasture"], path)
    path = np.where(has_l & ~k_ok & (p_share < 0.5), PATH["other use"], path)
    path = np.where(k_ok, PATH["crop, timing uncertain"], path)
    path = np.where(k_ok & (k_lo - l_hi >= 2) & p_between, PATH["crop via pasture"], path)
    path = np.where(k_ok & (k_hi - l_lo <= 1), PATH["direct to crop"], path)
    path = np.where(has_l & has_k & (k_hi < l_lo), PATH["inconsistent"], path)
    path = np.where(regrew, PATH["regrew"], path)
    path = np.where(provisional, PATH["provisional"], path)
    path = np.where(unstable, PATH["unstable"], path)
    path = np.where(has_l, path, 0).astype(np.uint8)

    # --- origin of cropland that appeared during the record
    pre_k = (yr_c < k_hi[None, :]) & live  # everything seen before the first cropland sighting
    a_share = (a_c & pre_k).sum(0) / np.maximum(pre_k.sum(0), 1)
    orig = np.zeros(N, np.uint8)
    orig = np.where(has_k, ORIG["unresolved"], orig)
    orig = np.where(
        has_k & ~has_l & (a_share >= 0.8) & (pre_k.sum(0) >= 1), ORIG["anthropic at start"], orig
    )
    cleared_first = has_k & has_l & (l_hi <= k_hi)
    orig = np.where(cleared_first, subtype, orig)  # subtype codes 1..3 match ORIGINS 1..3
    orig = np.where(crop_start, ORIG["crop at start"], orig).astype(np.uint8)

    # --- start group for pixels without a loss event (most common valid token)
    counts = np.stack([((tok == x) & valid).sum(0) for x in (F, W, S, P, C, R)])
    mode_tok = np.array([F, W, S, P, C, R], np.uint8)[np.argmax(counts, axis=0)]
    mode_tok = np.where(valid.any(0), mode_tok, U)

    flags = np.zeros(N, np.uint8)
    flags |= np.where(provisional, FL_PROVISIONAL, 0).astype(np.uint8)
    flags |= np.where(edge, FL_EDGE, 0).astype(np.uint8)
    flags |= np.where(undated, FL_UNDATED, 0).astype(np.uint8)
    flags |= np.where(unstable, FL_UNSTABLE, 0).astype(np.uint8)
    flags |= np.where(flood_frac >= 0.2, FL_FLOODPLAIN, 0).astype(np.uint8)
    flags |= np.where(water_frac >= 0.5, FL_WATER, 0).astype(np.uint8)
    flags |= np.where(recleared, FL_RECLEARED, 0).astype(np.uint8)
    flags |= np.where(has_k & k_trunc & (k_hi >= 2025), FL_K_PROVISIONAL, 0).astype(np.uint8)

    def yy(v, cond):
        return np.where(cond, v - 2000, 0).astype(np.uint8)

    return {
        "sub": subtype,
        "llo": yy(l_lo, has_l),
        "lhi": yy(l_hi, has_l),
        "klo": np.where(crop_start, 255, yy(k_lo, has_k)).astype(np.uint8),
        "khi": np.where(crop_start, 255, yy(k_hi, has_k)).astype(np.uint8),
        "g": yy(g_year, regrew),
        "path": path,
        "orig": orig,
        "flags": flags,
        "mode": mode_tok,
    }


def decode(ev: dict, amazon_biome: np.ndarray) -> np.ndarray:
    """Decoded land-use state per year (T, N) from event planes, for snapshots and areas.

    0 unknown, 1 forest, 2 savanna, 3 wetland, 4 anthropic at start, 5 cleared since 2002
    (not crop), 6 cropland, 7 water, 8 regrowth.
    """
    N = ev["sub"].shape[0]
    y = (YEAR_ARR - 2000)[:, None].astype(np.int16)
    sub, lhi, khi, g = (
        ev["sub"],
        ev["lhi"].astype(np.int16),
        ev["khi"].astype(np.int16),
        ev["g"].astype(np.int16),
    )
    mode = ev["mode"]
    has_l = sub > 0
    crop_start = ev["khi"] == 255
    has_k = (khi > 0) & ~crop_start
    natural_of = np.zeros(256, np.uint8)
    natural_of[[F]] = 1
    natural_of[[S]] = 2
    natural_of[[W]] = 3
    base = np.where(has_l, np.array([0, 1, 2, 3], np.uint8)[sub], natural_of[mode])
    base = np.where(~has_l & ((mode == P) | (mode == R)), 4, base)
    # Mostly-cropland pixels start as cropland only if the crop record says so; otherwise they are
    # open farmland until the crop arrival the rules dated (or could not date).
    base = np.where(~has_l & (mode == C), np.where(crop_start, 6, 4), base)
    base = np.where(~has_l & amazon_biome & (base == 3), 1, base)
    out = np.broadcast_to(base[None, :], (NY, N)).copy()
    # events, in time order
    out = np.where(has_l[None, :] & (y >= lhi[None, :]), 5, out)
    out = np.where(has_k[None, :] & (y >= khi[None, :]), 6, out)
    out = np.where(crop_start[None, :], 6, out)
    out = np.where((g > 0)[None, :] & (y >= g[None, :]), 8, out)
    out = np.where((ev["flags"] & FL_WATER)[None, :] > 0, 7, out)
    out = np.where((mode == U)[None, :] & ((ev["flags"] & FL_WATER) == 0)[None, :], 0, out)
    return out.astype(np.uint8)
