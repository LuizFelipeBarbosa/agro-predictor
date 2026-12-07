"""Run configuration: what to classify, where, and with how much hardware."""

from dataclasses import dataclass, replace
from pathlib import Path

from agro_predictor import class_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
ROI_DIR = PROJECT_ROOT / "data" / "roi"
LABELS_DIR = PROJECT_ROOT / "data" / "labels"
LABELS_CSV_PATH = LABELS_DIR / "labels.csv"
LABELS_CACHE_DIR = LABELS_DIR / "cache"
ALL_UFS: tuple[str, ...] = (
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
)
TIMELAPSE_ROOT = PROJECT_ROOT / "data" / "timelapse"
TIMELAPSE_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "timelapse"
KNOWN_BANDS = ("NDVI", "EVI", "BLUE", "RED", "NIR", "MIR")
CANNED_SAMPLE_BANDS = ("NDVI", "EVI", "NIR", "MIR")
DEFAULT_FOOTPRINT_CLASSES: tuple[str, ...] = ("Urban",)


@dataclass(frozen=True)
class Recipe:
    name: str
    bands: tuple[str, ...]
    num_trees: int
    smooth_window_size: int | None
    smooth_neigh_fraction: float | None
    smooth_smoothness: float | None
    prior_tau: float | None
    footprint_classes: tuple[str, ...]
    legend_version: str
    extra_classes: tuple[str, ...] = ()


RECIPES: dict[str, Recipe] = {
    "v1": Recipe(
        "v1",
        ("NDVI", "EVI"),
        100,
        None,
        None,
        None,
        None,
        ("Urban",),
        "mb-c10-v2",
    ),
    "v3": Recipe(
        "v3",
        ("NDVI", "EVI", "NIR", "MIR"),
        200,
        5,
        0.5,
        10.0,
        None,
        ("Urban", "Sugarcane", "Coffee", "Rice"),
        "mb-c10-v3",
    ),
}
RECIPES["v3x"] = replace(
    RECIPES["v3"],
    name="v3x",
    legend_version="mb-c10-v3x",
    extra_classes=("Other_Crop",),
)
# Empirically tuned across MS, RS, BA, and AM map-stratified v6 audits:
# gentle prevalence prior (tau=0.12) cuts 4-state area MAPE ~3.8x while lifting OA +10.8pp.
RECIPES["v4"] = replace(
    RECIPES["v3"],
    name="v4",
    prior_tau=0.12,
)

# BDC data on data.inpe.br is open access (verified 2026-08: anonymous range
# requests succeed) and sits ships a default token, so no BDC_ACCESS_KEY is
# required; if the user sets one, sits picks it up from the environment.
BDC_STAC_URL = "https://data.inpe.br/bdc/stac/v1"

# MOD13Q1 has 23 16-day composites per year. BDC's composite periods start
# Aug 29 / Sep 14 / ...; starting Sep 14 yields exactly 23 instances through
# Aug 28, matching the training samples' timeline (a Sep 1 start pulls in the
# overlapping Aug 29 composite and yields 24).
CROP_YEAR_START = "2023-09-14"
CROP_YEAR_END = "2024-08-31"


def crop_year_end(end_date: str) -> int:
    """Return the crop-year end year from an ISO end date."""
    return int(end_date[:4])


# ~55 x 50 km over the Maracaju/Dourados soy belt, chosen so that soy,
# pasture and cerrado all appear in a cheap smoke run.
SMOKE_BBOX = {
    "lon_min": -55.60,
    "lat_min": -21.80,
    "lon_max": -55.05,
    "lat_max": -21.35,
}

# Mainland Brazil, loose sanity bounds for label coordinates (catches swapped
# or positive coordinates, not state membership).
BRAZIL_BBOX = {
    "lon_min": -74.1,
    "lat_min": -33.8,
    "lon_max": -34.7,
    "lat_max": 5.3,
}


@dataclass(frozen=True)
class RunConfig:
    name: str
    start_date: str
    end_date: str
    roi: dict | Path
    bands: tuple[str, ...] = ("NDVI", "EVI")
    collection: str = "MOD13Q1-6.1"
    source: str = "BDC"
    memsize_gb: int = 8
    multicores: int = 4
    num_trees: int = 100
    mtry: int | None = None
    rebalance: tuple[int, int] | None = None
    smooth_window_size: int | None = None
    smooth_neigh_fraction: float | None = None
    smooth_smoothness: float | None = None
    smooth_per_tile: bool = False
    version: str = "v1"
    recipe: str | None = None
    use_labels: bool = True
    # When set, train ONLY on series extracted at these points (era-calibrated
    # samples, e.g. from MapBiomas) instead of the canned sitsdata set.
    samples_csv: Path | None = None
    human_labels_csv: Path | None = None
    local_data_dir: Path | None = None
    # When set, restrict a local-cache cube to these tiles (tiles outside the
    # ROI polygon make sits_classify fail with a terra "invalid extent").
    local_tiles: tuple[str, ...] | None = None
    prior_tau: float | None = None
    footprint_classes: tuple[str, ...] = DEFAULT_FOOTPRINT_CLASSES

    def __post_init__(self) -> None:
        unknown = sorted(set(self.bands) - set(KNOWN_BANDS))
        if unknown:
            raise ValueError(
                f"Unknown band(s): {', '.join(unknown)}. Known bands: {', '.join(KNOWN_BANDS)}"
            )

    @property
    def output_dir(self) -> Path:
        return OUTPUT_ROOT / self.name


def apply_recipe(cfg: RunConfig, recipe: Recipe) -> RunConfig:
    """Return cfg with every recipe field applied and cfg.recipe set to recipe.name."""
    return replace(
        cfg,
        bands=recipe.bands,
        num_trees=recipe.num_trees,
        smooth_window_size=recipe.smooth_window_size,
        smooth_neigh_fraction=recipe.smooth_neigh_fraction,
        smooth_smoothness=recipe.smooth_smoothness,
        prior_tau=recipe.prior_tau,
        footprint_classes=recipe.footprint_classes,
        recipe=recipe.name,
    )


def validate_human_labels_config(config: RunConfig) -> None:
    """Require a base point CSV whenever human labels are configured."""
    if config.human_labels_csv is not None and config.samples_csv is None:
        raise ValueError("--human-labels-csv requires --samples-csv")


def validate_canned_sample_bands(bands: tuple[str, ...]) -> None:
    """Reject bands that are absent from the bundled Mato Grosso samples."""
    unsupported = sorted(set(bands) - set(CANNED_SAMPLE_BANDS))
    if unsupported:
        raise ValueError(
            f"Canned samples do not support band(s): {', '.join(unsupported)}. "
            f"Available canned bands: {', '.join(CANNED_SAMPLE_BANDS)}"
        )


def smoke() -> RunConfig:
    return RunConfig(
        name="smoke",
        start_date=CROP_YEAR_START,
        end_date=CROP_YEAR_END,
        roi=SMOKE_BBOX,
    )


def full_state(
    uf: str = "MS",
    start_date: str = CROP_YEAR_START,
    end_date: str = CROP_YEAR_END,
) -> RunConfig:
    uf = uf.lower()
    return RunConfig(
        name=f"{uf}-{start_date[:4]}-{end_date[:4]}",
        start_date=start_date,
        end_date=end_date,
        roi=ROI_DIR / f"{uf}_boundary.geojson",
        memsize_gb=12,
        multicores=6,
    )


@dataclass(frozen=True)
class ClassStyle:
    name: str
    display: str
    color: str


CLASSES: tuple[ClassStyle, ...] = tuple(
    ClassStyle(entry.name, entry.display, entry.color) for entry in class_catalog.load_catalog()
)

CLASS_NAMES: tuple[str, ...] = tuple(style.name for style in CLASSES)
CANNED_CLASSES: tuple[str, ...] = (
    "Cerrado",
    "Forest",
    "Pasture",
    "Soy_Corn",
    "Soy_Cotton",
    "Soy_Fallow",
    "Soy_Millet",
)


def class_style(name: str) -> ClassStyle:
    """Return the registered style or a stable tab10 fallback."""
    import hashlib

    from matplotlib import colormaps
    from matplotlib import colors as mcolors

    styles = {style.name: style for style in CLASSES}
    if name in styles:
        return styles[name]

    color_index = hashlib.sha256(name.encode("utf-8")).digest()[0] % 10
    color = mcolors.to_hex(colormaps["tab10"](color_index))
    return ClassStyle(name=name, display=name, color=color)
