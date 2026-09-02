"""Published benchmark land-use tables."""

import json
from functools import cache

from agro_predictor import config

SIGA_MS_2023_24 = {
    "pasture": 48.3,
    "native": 30.7,
    "soybean": 11.8,
    "eucalyptus": 4.1,
    "sugarcane": 2.5,
}
# SIGA-MS "Uso e Ocupacao do Solo", MS 1a safra 2024/2025 (Famasul Boletim
# SigaBov Ed. 74, Aug 2026; state total 35,714,492 ha). The full 2025/26
# table was not yet published as of Aug 2026 — for 2025/26 maps this is
# the freshest full benchmark; 2025/26 point references: SIGA-MS final
# soybean 4,620,446.8 ha (~12.9% of state), CONAB 11o levantamento
# soybean 4,372,500 ha.
SIGA_MS_2024_25 = {
    "pasture": 46.7,
    "native": 30.8,
    "soybean": 12.7,
    "eucalyptus": 4.8,
    "sugarcane": 2.5,
}

BENCHMARKS = {
    "siga-ms-2023-24": SIGA_MS_2023_24,
    "siga-ms-2024-25": SIGA_MS_2024_25,
}
BENCHMARK_CATEGORIES: dict[str, tuple[str, ...]] = {
    "soybean": (
        "Soybean",
        "Soy_Corn",
        "Soy_Cotton",
        "Soy_Fallow",
        "Soy_Millet",
        "Soy_Sorghum",
    ),
    "other_crop": ("Other_Crop",),
    "eucalyptus": ("Planted_Forest",),
    "native": ("Cerrado", "Forest", "Wetland", "Grassland"),
    "pasture": ("Pasture",),
    "sugarcane": ("Sugarcane",),
    "water": ("Water",),
}


@cache
def _state_areas_km2() -> dict[str, float]:
    path = config.PROJECT_ROOT / "benchmarks" / "ibge_state_areas_km2.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {uf.upper(): float(area) for uf, area in payload["series"].items()}


def state_area_km2(uf: str) -> float | None:
    """Return the IBGE state area for a UF code, or None when it is unknown."""
    return _state_areas_km2().get(uf.upper())


def brazil_area_km2() -> float:
    """Return the sum of the 27 IBGE state areas."""
    return sum(_state_areas_km2().values())
