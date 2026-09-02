#!/usr/bin/env python3
"""Validate the official-reference benchmark files in this directory (stdlib only).

Checks each JSON file for the shared schema (source/retrieved_on/units/notes/series), valid UF codes,
4-digit year strings and finite non-negative values, prints per-file coverage and runs two cross-checks:
the PRODES national Amazon+Cerrado sum and CONAB national soy vs conab_soy_full.json (if available).
Exit status is 1 when any check fails.
"""

import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UFS = {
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
}
REGIONS = UFS | {"BR"}
YEAR = re.compile(r"^\d{4}$")
PRODES_EXPECTED_SUM = (
    627_748.0  # km2, Amazon 2000-2025 + Cerrado 2002-2025 as computed by the earlier session
)
CONAB_SOY_REF = os.environ.get(
    "CONAB_SOY_FULL_JSON",
    "/private/tmp/claude-501/-Users-luiz-Developer-agro-predictor/419eda41-c778-4d30-b334-c307d2402fd3/scratchpad/conab_soy_full.json",
)

failures = []


def fail(msg):
    failures.append(msg)
    print("  FAIL:", msg)


def load(name):
    path = os.path.join(HERE, name)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("source", "retrieved_on", "units", "notes", "series"):
        if key not in data:
            fail(f"{name}: missing top-level key {key!r}")
    if not isinstance(data.get("source"), list) or not data["source"]:
        fail(f"{name}: source must be a non-empty list")
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(data.get("retrieved_on", ""))):
        fail(f"{name}: retrieved_on is not an ISO date")
    return data


def check_value(name, path, v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        fail(f"{name}: {path} = {v!r} is not a finite non-negative number")


def check_region_years(name, region_map, path):
    """region_map: {UF-or-BR: {year: value}}. Returns (ufs, years) covered."""
    ufs, years = set(), set()
    if not isinstance(region_map, dict) or not region_map:
        fail(f"{name}: {path} is not a non-empty mapping")
        return ufs, years
    for region, series in region_map.items():
        if region not in REGIONS:
            fail(f"{name}: {path} has invalid region code {region!r}")
        if not isinstance(series, dict) or not series:
            fail(f"{name}: {path}/{region} is not a non-empty mapping")
            continue
        for year, v in series.items():
            if not (isinstance(year, str) and YEAR.match(year)):
                fail(f"{name}: {path}/{region} has non 4-digit year key {year!r}")
            check_value(name, f"{path}/{region}/{year}", v)
        ufs.add(region)
        years.update(series)
    return ufs, years


def describe(ufs, years):
    uf_part = f"{len(ufs - {'BR'})} UFs" + (" + BR" if "BR" in ufs else "")
    if len(ufs - {"BR"}) < 27:
        uf_part += " (" + " ".join(sorted(ufs - {"BR"})) + ")"
    yrs = sorted(years)
    return f"{uf_part}; years {yrs[0]}-{yrs[-1]} ({len(yrs)} distinct)" if yrs else uf_part


def check_ibge():
    name = "ibge_state_areas_km2.json"
    print(f"== {name}")
    d = load(name)
    series = d["series"]
    missing = UFS - set(series)
    extra = set(series) - UFS
    if missing:
        fail(f"{name}: missing UFs {sorted(missing)}")
    if extra:
        fail(f"{name}: unexpected keys {sorted(extra)}")
    for uf, v in series.items():
        check_value(name, uf, v)
    if d["units"] != "km2":
        fail(f"{name}: units should be km2")
    for uf, expected in (("MS", 357142.01), ("GO", 340242.86)):
        if uf in series and round(series[uf], 2) != expected:
            fail(f"{name}: {uf} = {series[uf]} but repo config expects {expected}")
    total = sum(series.values())
    print(
        f"  {len(series)} UFs; total {total:,.3f} km2; MS={series.get('MS')} GO={series.get('GO')}"
    )


def check_prodes():
    name = "prodes_annual.json"
    print(f"== {name}")
    d = load(name)
    if d["units"] != "km2":
        fail(f"{name}: units should be km2")
    if d.get("cerrado_biennial_until") != 2012:
        fail(f"{name}: cerrado_biennial_until should be 2012")
    for biome in ("amazon", "cerrado"):
        if biome not in d["series"]:
            fail(f"{name}: series is missing {biome!r}")
            continue
        ufs, years = check_region_years(name, d["series"][biome], biome)
        print(f"  {biome}: {describe(ufs, years)}")
        br = d["series"][biome].get("BR", {})
        for year in years:
            uf_sum = sum(
                v[year] for uf, v in d["series"][biome].items() if uf != "BR" and year in v
            )
            if year in br and abs(uf_sum - br[year]) > 0.05:
                fail(f"{name}: {biome} BR {year} = {br[year]} but UFs sum to {uf_sum:.2f}")
    amazon = d["series"].get("amazon", {}).get("BR", {})
    cerrado = d["series"].get("cerrado", {}).get("BR", {})
    total = sum(v for y, v in amazon.items() if 2000 <= int(y) <= 2025) + sum(cerrado.values())
    print(
        f"  cross-check: national Amazon (2000-2025 rates) + Cerrado (biennial 2002-2012 + annual 2013-2025) = "
        f"{total:,.1f} km2 (expected ~{PRODES_EXPECTED_SUM:,.0f})"
    )
    if abs(total - PRODES_EXPECTED_SUM) > 0.001 * PRODES_EXPECTED_SUM:
        fail(
            f"{name}: PRODES national sum {total:,.1f} differs from expected {PRODES_EXPECTED_SUM:,.0f} by more than 0.1%"
        )


def check_conab():
    name = "conab_state_series.json"
    print(f"== {name}")
    d = load(name)
    if d["units"] != "km2":
        fail(f"{name}: units should be km2")
    expected_crops = {"soy", "sugarcane", "rice", "coffee", "cotton", "corn_first", "corn_second"}
    missing = expected_crops - set(d["series"])
    if missing:
        fail(f"{name}: missing crops {sorted(missing)}")
    for crop, region_map in d["series"].items():
        ufs, years = check_region_years(name, region_map, crop)
        print(f"  {crop}: {describe(ufs, years)}")
        br = region_map.get("BR", {})
        for year in years:
            uf_sum = sum(v[year] for uf, v in region_map.items() if uf != "BR" and year in v)
            if year in br and crop != "coffee" and abs(uf_sum - br[year]) > 0.05:
                fail(f"{name}: {crop} BR {year} = {br[year]} but UFs sum to {uf_sum:.3f}")
    soy_br = d["series"].get("soy", {}).get("BR", {})
    if os.path.exists(CONAB_SOY_REF):
        with open(CONAB_SOY_REF, encoding="utf-8") as handle:
            ref = json.load(handle)
        worst = 0.0
        for year, row in ref.items():
            if year not in soy_br:
                fail(f"{name}: soy BR is missing {year} present in conab_soy_full.json")
                continue
            diff = abs(soy_br[year] - row["area_kha"] * 10)
            worst = max(worst, diff)
            if diff > 0.05:
                fail(
                    f"{name}: soy BR {year} = {soy_br[year]} km2 vs conab_soy_full {row['area_kha'] * 10} km2"
                )
        print(
            f"  cross-check: soy BR vs conab_soy_full.json: {len(ref)} years compared, max |diff| = {worst:.3f} km2"
        )
    else:
        print(f"  cross-check skipped: {CONAB_SOY_REF} not found (set CONAB_SOY_FULL_JSON)")
        print("  soy BR sample:", {y: soy_br[y] for y in ("2020", "2025") if y in soy_br})


def check_mapbiomas():
    name = "mapbiomas_state_series.json"
    print(f"== {name}")
    d = load(name)
    if d["units"] != "km2":
        fail(f"{name}: units should be km2")
    expected = {
        "Forest",
        "Cerrado",
        "Mangrove",
        "Floodable_Forest",
        "Planted_Forest",
        "Wetland",
        "Grassland",
        "Pasture",
        "Sugarcane",
        "Mosaic",
        "Beach_Dune",
        "Urban",
        "Other_Nonvegetated",
        "Rocky",
        "Mining",
        "Water",
        "Soybean",
        "Rice",
        "Other_Temporary_Crop",
        "Coffee",
        "Citrus",
        "Other_Perennial_Crop",
        "Cotton",
        "Agriculture",
        "Native_Vegetation",
    }
    missing = expected - set(d["series"])
    if missing:
        fail(f"{name}: missing classes {sorted(missing)}")
    for cls, region_map in d["series"].items():
        ufs, years = check_region_years(name, region_map, cls)
        yrs = sorted(years)
        if yrs and (yrs[0] != "2000" or yrs[-1] != "2024" or len(yrs) != 25):
            fail(
                f"{name}: {cls} years are {yrs[0]}-{yrs[-1]} ({len(yrs)}), expected 2000-2024 complete"
            )
        print(f"  {cls}: {describe(ufs, years)}")
    br2024 = {cls: rm.get("BR", {}).get("2024") for cls, rm in d["series"].items()}
    print(
        "  BR 2024 km2: "
        + ", ".join(
            f"{c}={br2024[c]:,.0f}"
            for c in ("Forest", "Pasture", "Soybean", "Agriculture", "Native_Vegetation")
            if br2024.get(c) is not None
        )
    )


def main():
    for check in (check_ibge, check_prodes, check_conab, check_mapbiomas):
        try:
            check()
        except Exception as e:  # noqa: BLE001 -- keep going so one broken file does not hide the others
            fail(f"{check.__name__}: {type(e).__name__}: {e}")
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("All benchmark files passed schema, coverage and cross-checks.")


if __name__ == "__main__":
    main()
