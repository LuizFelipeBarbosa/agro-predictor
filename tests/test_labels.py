import logging
import re
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from agro_predictor import config
from agro_predictor.labels import (
    LABELS_SCHEMA,
    PROVENANCE_COLUMNS,
    _dedupe_key,
    _dedupe_keys,
    add_label,
    canonical_frame,
    extraction_cache_key,
    filter_labels_to_window,
    import_labels,
    load_labels,
    merge_review_frames,
    spatial_train_holdout_split,
    validate_labels,
)


def _valid_frame(**overrides):
    row = {
        "longitude": -54.5,
        "latitude": -20.5,
        "start_date": "2023-09-14",
        "end_date": "2024-08-31",
        "label": "Pasture",
        "source": "field",
        "note": "checked",
        "added_on": "2026-08-19",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_validate_labels_accepts_valid_frame():
    assert validate_labels(_valid_frame()) == []


def test_validate_labels_rejects_longitude_outside_brazil():
    errors = validate_labels(_valid_frame(longitude=-80.0))
    assert any("line 2" in error and "longitude" in error for error in errors)


def test_validate_labels_rejects_reversed_dates():
    errors = validate_labels(_valid_frame(start_date="2024-08-31", end_date="2023-09-14"))
    assert any(
        "line 2" in error and "start_date must be before end_date" in error for error in errors
    )


def test_validate_labels_rejects_unparseable_date():
    errors = validate_labels(_valid_frame(start_date="not-a-date"))
    assert any("line 2" in error and "start_date" in error for error in errors)


def test_validate_labels_rejects_empty_label():
    errors = validate_labels(_valid_frame(label=""))
    assert any("line 2" in error and "must not be empty" in error for error in errors)


def test_validate_labels_rejects_reserved_label():
    errors = validate_labels(_valid_frame(label="NoClass"))
    assert any("line 2" in error and "NoClass" in error for error in errors)


def test_validate_labels_rejects_invalid_label_characters():
    errors = validate_labels(_valid_frame(label="Soy Corn"))
    assert any("line 2" in error and "must match" in error for error in errors)


def test_validate_labels_requires_canonical_class_case():
    errors = validate_labels(_valid_frame(label="pasture"))
    assert any("line 2" in error and "Pasture" in error for error in errors)


def test_validate_labels_reports_missing_schema_once():
    frame = _valid_frame().drop(columns="end_date")
    errors = validate_labels(frame)
    assert len(errors) == 1
    assert "end_date" in errors[0]


def test_add_label_creates_file_with_header(tmp_path):
    path = tmp_path / "nested" / "labels.csv"
    add_label(-54.5, -20.5, "Pasture", path=path)

    assert path.read_text().splitlines()[0] == ",".join(LABELS_SCHEMA + PROVENANCE_COLUMNS)
    assert len(load_labels(path)) == 1


def test_add_label_appends_without_duplicate_header(tmp_path):
    path = tmp_path / "labels.csv"
    add_label(-54.5, -20.5, "Pasture", path=path)
    add_label(-54.4, -20.4, "Cerrado", path=path)

    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert sum(line.startswith("longitude,latitude") for line in lines) == 1


def test_add_label_uses_crop_dates_and_stamps_added_on(tmp_path):
    path = tmp_path / "labels.csv"
    add_label(-54.5, -20.5, "Pasture", path=path)

    row = load_labels(path).iloc[0]
    assert row["start_date"] == config.CROP_YEAR_START
    assert row["end_date"] == config.CROP_YEAR_END
    assert row["added_on"] == date.today().isoformat()  # noqa: DTZ011


def test_add_label_rejects_invalid_coordinate_without_writing(tmp_path):
    path = tmp_path / "labels.csv"
    with pytest.raises(ValueError, match="longitude"):
        add_label(-80.0, -20.5, "Pasture", path=path)
    assert not path.exists()


def test_import_labels_adds_rows_and_fills_provenance(tmp_path):
    src = tmp_path / "incoming.csv"
    path = tmp_path / "stored" / "labels.csv"
    pd.DataFrame(
        [
            {
                "longitude": -54.5,
                "latitude": -20.5,
                "start_date": "2023-09-14",
                "end_date": "2024-08-31",
                "label": "Pasture",
            },
            {
                "longitude": -54.4,
                "latitude": -20.4,
                "start_date": "2023-09-14",
                "end_date": "2024-08-31",
                "label": "Cerrado",
            },
        ]
    ).to_csv(src, index=False)

    assert import_labels(src, path) == 2
    imported = load_labels(path)
    assert len(imported) == 2
    assert imported["source"].tolist() == ["", ""]
    assert imported["note"].tolist() == ["", ""]
    assert imported["added_on"].tolist() == [date.today().isoformat()] * 2  # noqa: DTZ011


def test_import_labels_replaces_existing_dedupe_key(tmp_path):
    path = tmp_path / "labels.csv"
    src = tmp_path / "incoming.csv"
    add_label(-54.5000001, -20.5000001, "Pasture", note="old", path=path)
    _valid_frame(
        longitude=-54.5000002,
        latitude=-20.5000002,
        label="Cerrado",
        note="corrected",
    ).to_csv(src, index=False)

    assert import_labels(src, path) == 1
    imported = load_labels(path)
    assert len(imported) == 1
    assert imported.iloc[0]["label"] == "Cerrado"
    assert imported.iloc[0]["note"] == "corrected"


def test_import_labels_bad_row_reports_source_line(tmp_path):
    src = tmp_path / "incoming.csv"
    path = tmp_path / "labels.csv"
    pd.concat([_valid_frame(), _valid_frame(latitude=-40.0)], ignore_index=True).to_csv(
        src, index=False
    )

    with pytest.raises(ValueError, match="CSV line 3"):
        import_labels(src, path)
    assert not path.exists()


def test_canonical_frame_has_schema_only_and_is_deterministic():
    first = _valid_frame(longitude=-54.4, label="Cerrado")
    second = _valid_frame(longitude=-54.5, label="Pasture")
    forward = pd.concat([first, second], ignore_index=True)
    reverse = pd.concat([second, first], ignore_index=True)

    canonical = canonical_frame(forward)
    assert tuple(canonical.columns) == LABELS_SCHEMA
    assert canonical["longitude"].tolist() == [-54.5, -54.4]
    pd.testing.assert_frame_equal(canonical, canonical_frame(reverse))


def test_filter_labels_to_window_keeps_overlaps_and_touching_boundaries():
    labels = pd.concat(
        [
            _valid_frame(note="overlap", start_date="2024-01-01", end_date="2024-02-01"),
            _valid_frame(note="before", start_date="2022-09-14", end_date="2023-09-13"),
            _valid_frame(note="after", start_date="2024-09-01", end_date="2025-08-31"),
            _valid_frame(note="touches-start", start_date="2022-09-14", end_date="2023-09-14"),
            _valid_frame(note="touches-end", start_date="2024-08-31", end_date="2025-08-31"),
        ],
        ignore_index=True,
    )

    filtered = filter_labels_to_window(labels, "2023-09-14", "2024-08-31")

    assert filtered["note"].tolist() == ["overlap", "touches-start", "touches-end"]
    assert filtered.index.tolist() == [0, 1, 2]


def test_extraction_cache_key_is_stable_and_sensitive():
    first = pd.concat(
        [_valid_frame(longitude=-54.4), _valid_frame(longitude=-54.5)], ignore_index=True
    )
    second = first.iloc[::-1].reset_index(drop=True)
    settings = ("2023-09-14", "2024-08-31", ("NDVI", "EVI"), "MOD13Q1-6.1")

    key = extraction_cache_key(first, *settings)
    assert key == extraction_cache_key(second, *settings)
    assert re.fullmatch(r"[0-9a-f]{16}", key)

    changed_row = first.copy()
    changed_row.loc[0, "label"] = "Cerrado"
    assert extraction_cache_key(changed_row, *settings) != key
    assert extraction_cache_key(first, settings[0], settings[1], ("NDVI",), settings[3]) != key
    assert extraction_cache_key(first, "2023-10-01", settings[1], settings[2], settings[3]) != key


def test_merge_review_frames_combines_sorts_and_preserves_missing_points():
    user = pd.DataFrame(
        [
            [-54.0, -20.0, "2023-09-14", "2024-08-31", "Pasture"],
            [-53.0, -21.0, "2023-09-14", "2024-08-31", "Cerrado"],
            [-55.0, -22.0, "2023-09-14", "2024-08-31", "Forest"],
        ],
        columns=LABELS_SCHEMA,
    )
    classes = pd.DataFrame(
        [
            {"longitude": -54.0000004, "latitude": -20.0000004, "label": "Pasture"},
            {"longitude": -53.0000004, "latitude": -21.0000004, "label": "Pasture"},
        ]
    )
    probabilities = pd.DataFrame(
        [
            {
                "longitude": -54.0000004,
                "latitude": -20.0000004,
                "Pasture": 0.87654,
                "Cerrado": 0.12346,
            },
            {
                "longitude": -53.0000004,
                "latitude": -21.0000004,
                "Pasture": 0.65432,
                "Cerrado": 0.34568,
            },
        ]
    )

    review = merge_review_frames(user, classes, probabilities)

    assert review.columns.tolist() == [
        "longitude",
        "latitude",
        "user_label",
        "predicted_label",
        "match",
        "prob_Pasture",
        "prob_Cerrado",
    ]
    assert review["match"].tolist() == [False, False, True]

    mismatch = review.loc[review["longitude"] == -53.0].iloc[0]
    assert mismatch["user_label"] == "Cerrado"
    assert mismatch["predicted_label"] == "Pasture"
    assert mismatch["prob_Pasture"] == 0.6543

    missing = review.loc[review["longitude"] == -55.0].iloc[0]
    assert pd.isna(missing["predicted_label"])
    assert not missing["match"]
    assert pd.isna(missing["prob_Pasture"])


def _spatial_split_frame() -> pd.DataFrame:
    rows = []
    for cell_index in range(20):
        longitude = -55.25 + cell_index * 0.5
        rows.extend(
            [
                {"longitude": longitude, "latitude": -20.25, "label": "Cerrado"},
                {"longitude": longitude + 0.01, "latitude": -20.24, "label": "Pasture"},
                {"longitude": longitude + 0.02, "latitude": -20.23, "label": "Soybean"},
                {"longitude": longitude + 0.03, "latitude": -20.22, "label": "Corn"},
            ]
        )
    rows.extend(
        {"longitude": -45.25 + offset, "latitude": -20.25, "label": "Rare"}
        for offset in (0.0, 0.01, 0.02)
    )
    return pd.DataFrame(rows)


def test_spatial_train_holdout_split_is_deterministic_and_stratified(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    frame = _spatial_split_frame()

    first_train, first_holdout = spatial_train_holdout_split(frame, seed=42)
    second_train, second_holdout = spatial_train_holdout_split(frame, seed=42)

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_holdout, second_holdout)
    for label, count in frame["label"].value_counts().items():
        if count >= 5:
            assert label in set(first_train["label"])
            assert label in set(first_holdout["label"])
    assert (first_train["label"] == "Rare").sum() == 3
    assert "Rare" not in set(first_holdout["label"])
    assert "split guard violated" not in caplog.text
    assert set(np.floor(first_holdout["longitude"] / 0.5).astype(int)) == {
        -101,
        -99,
        -96,
        -95,
    }


def test_spatial_train_holdout_split_keeps_grid_cells_disjoint_and_approximately_sized():
    frame = _spatial_split_frame()

    train, holdout = spatial_train_holdout_split(frame, holdout_fraction=0.2, cell_deg=0.5)

    def cells(side: pd.DataFrame) -> set[tuple[int, int]]:
        return set(
            zip(
                np.floor(side["longitude"] / 0.5).astype(int),
                np.floor(side["latitude"] / 0.5).astype(int),
                strict=True,
            )
        )

    assert cells(train).isdisjoint(cells(holdout))
    # Whole-cell assignment can overshoot the target by at most this fixture's 4-point cell.
    assert abs(len(holdout) - 0.2 * len(frame)) <= 4


def _cell_rows(label: str, longitude: float, count: int) -> list[dict]:
    return [
        {
            "longitude": longitude + index * 0.001,
            "latitude": -20.25 + index * 0.001,
            "label": label,
        }
        for index in range(count)
    ]


def _to_sugarcane_split_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            *_spatial_split_frame().to_dict("records"),
            *_cell_rows("Sugarcane", -55.45, 27),
            *_cell_rows("Sugarcane", -54.45, 173),
        ]
    )


def test_spatial_split_guard_reassigns_class_with_too_little_train_data(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    frame = _to_sugarcane_split_frame()

    train, holdout = spatial_train_holdout_split(frame, seed=6)

    assert (train["label"] == "Sugarcane").sum() == 160
    assert (holdout["label"] == "Sugarcane").sum() == 40
    assert (
        "split guard violated for Sugarcane: 27 train / 173 holdout "
        "(train share 0.14 < 0.50); using point-level split"
    ) in caplog.text


def test_spatial_split_guard_reassigns_cell_concentrated_holdout(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    rows = []
    for cell_index in range(70):
        longitude = -70.25 + cell_index * 0.5
        for label in ("Alpha", "Beta", "Gamma", "Delta"):
            rows.extend(_cell_rows(label, longitude, 1))
    for cell_index, count in enumerate((71, 1, 1, 25, 24, 24)):
        rows.extend(_cell_rows("Cerrado", -70.25 + cell_index * 0.5, count))
    frame = pd.DataFrame(rows)

    train, holdout = spatial_train_holdout_split(frame, seed=19727)

    assert (train["label"] == "Cerrado").sum() == 117
    assert (holdout["label"] == "Cerrado").sum() == 29
    assert (
        "split guard violated for Cerrado: 73 train / 73 holdout "
        "(one cell holds 0.97 of holdout (>0.25)); using point-level split"
    ) in caplog.text


def test_spatial_split_guard_reduces_oversized_class_share(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    rows = []
    for cell_index in range(20):
        longitude = -60.25 + cell_index * 0.5
        for label in ("Alpha", "Beta", "Gamma", "Delta"):
            rows.extend(_cell_rows(label, longitude, 3))
    for cell_index in range(10):
        rows.extend(_cell_rows("Dominant", -60.25 + cell_index * 0.5, 10))
    frame = pd.DataFrame(rows)

    train, holdout = spatial_train_holdout_split(frame, seed=311)

    dominant_holdout = (holdout["label"] == "Dominant").sum()
    assert (train["label"] == "Dominant").sum() == 80
    assert dominant_holdout == 20
    assert dominant_holdout / len(holdout) < 0.45
    assert (
        "split guard violated for Dominant: 40 of 88 holdout points "
        "(0.45 > 0.25); using point-level split"
    ) in caplog.text


def test_spatial_split_guard_fallback_is_deterministic():
    frame = _to_sugarcane_split_frame()

    first_train, first_holdout = spatial_train_holdout_split(frame, seed=6)
    second_train, second_holdout = spatial_train_holdout_split(frame, seed=6)

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_holdout, second_holdout)


def test_spatial_split_falls_back_for_classes_colocated_in_one_cell(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    frame = pd.DataFrame(
        [
            *_cell_rows("Planted_Forest", -54.45, 10),
            *_cell_rows("Soybean", -54.40, 10),
        ]
    )

    train, holdout = spatial_train_holdout_split(frame, seed=42)

    for label in ("Planted_Forest", "Soybean"):
        assert label in set(train["label"])
        assert label in set(holdout["label"])
    output = caplog.text
    assert (
        "spatial independence not achieved for Planted_Forest: all points in "
        "1 cell(s); using point-level split"
    ) in output
    assert (
        "spatial independence not achieved for Soybean: all points in "
        "1 cell(s); using point-level split"
    ) in output


def test_spatial_split_uses_safe_whole_cell_remedy_when_available(caplog):
    caplog.set_level(logging.INFO, logger="agro_predictor")
    frame = pd.DataFrame(
        [
            *_cell_rows("Fixable", -55.25, 3),
            *_cell_rows("Fixable", -54.75, 3),
            *_cell_rows("Other", -54.25, 5),
            *_cell_rows("Other", -53.75, 5),
        ]
    )

    train, holdout = spatial_train_holdout_split(
        frame,
        seed=42,
        min_holdout_cells=1,
        max_cell_share=1.0,
        max_class_share=1.0,
        concentrated_train_share=0.5,
    )

    assert "Fixable" in set(train["label"])
    assert "Fixable" in set(holdout["label"])
    train_cells = set(np.floor(train.loc[train["label"] == "Fixable", "longitude"] / 0.5))
    holdout_cells = set(np.floor(holdout.loc[holdout["label"] == "Fixable", "longitude"] / 0.5))
    assert train_cells.isdisjoint(holdout_cells)
    assert "spatial independence not achieved for Fixable" not in caplog.text


def test_spatial_split_keeps_every_nonrare_class_on_both_sides():
    frame = pd.DataFrame(
        [
            *_cell_rows("Fixable", -55.25, 3),
            *_cell_rows("Fixable", -54.75, 3),
            *_cell_rows("Spread", -54.25, 5),
            *_cell_rows("Spread", -53.75, 5),
            *_cell_rows("Local_A", -53.25, 6),
            *_cell_rows("Local_B", -53.20, 6),
            *_cell_rows("Rare", -52.75, 3),
        ]
    )

    train, holdout = spatial_train_holdout_split(frame, seed=7)

    for label, count in frame["label"].value_counts().items():
        if count >= 5:
            assert label in set(train["label"])
            assert label in set(holdout["label"])
    assert (train["label"] == "Rare").sum() == 3
    assert "Rare" not in set(holdout["label"])


def test_spatial_split_fallback_is_deterministic():
    frame = pd.DataFrame(
        [
            *_cell_rows("Planted_Forest", -54.45, 10),
            *_cell_rows("Soybean", -54.40, 10),
        ]
    )

    first_train, first_holdout = spatial_train_holdout_split(frame, seed=123)
    second_train, second_holdout = spatial_train_holdout_split(frame, seed=123)

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_holdout, second_holdout)


def test_dedupe_keys_match_row_level_keys():
    frame = pd.DataFrame(
        {
            "longitude": [12.3456789, -54.5000004, -0.0000004, -74.9999985],
            "latitude": [-9.8765432, -20.5000006, 0.0000004, -9.9999985],
            "start_date": ["2023-09-14", "2024-09-14", "2025-09-14", "2026-09-14"],
            "end_date": ["2024-08-31", "2025-08-31", "2026-08-31", "2027-08-31"],
        },
        index=[4, 2, 9, 1],
    )

    expected = [_dedupe_key(row) for _, row in frame.iterrows()]

    assert _dedupe_keys(frame) == expected


def test_spatial_split_matches_pre_refactor_golden_csv_bytes():
    fixture_csv = """longitude,latitude,start_date,end_date,label
-70.450,-9.250,2025-09-14,2026-08-10,Alpha
-70.449,-9.249,2025-09-14,2026-08-10,Alpha
-70.448,-9.248,2025-09-14,2026-08-10,Alpha
-70.447,-9.247,2025-09-14,2026-08-10,Alpha
-70.446,-9.246,2025-09-14,2026-08-10,Alpha
-70.445,-9.245,2025-09-14,2026-08-10,Alpha
-70.400,-9.250,2025-09-14,2026-08-10,Beta
-70.399,-9.249,2025-09-14,2026-08-10,Beta
-70.398,-9.248,2025-09-14,2026-08-10,Beta
-70.397,-9.247,2025-09-14,2026-08-10,Beta
-70.396,-9.246,2025-09-14,2026-08-10,Beta
-70.395,-9.245,2025-09-14,2026-08-10,Beta
-45.250,-9.250,2025-09-14,2026-08-10,Gamma
-45.249,-9.249,2025-09-14,2026-08-10,Gamma
-45.248,-9.248,2025-09-14,2026-08-10,Gamma
-44.750,-9.250,2025-09-14,2026-08-10,Gamma
-44.749,-9.249,2025-09-14,2026-08-10,Gamma
-44.748,-9.248,2025-09-14,2026-08-10,Gamma
-45.200,-9.250,2025-09-14,2026-08-10,Delta
-45.199,-9.249,2025-09-14,2026-08-10,Delta
-45.198,-9.248,2025-09-14,2026-08-10,Delta
-44.700,-9.250,2025-09-14,2026-08-10,Delta
-44.699,-9.249,2025-09-14,2026-08-10,Delta
-44.698,-9.248,2025-09-14,2026-08-10,Delta
-50.250,-9.250,2025-09-14,2026-08-10,Rare
-50.249,-9.249,2025-09-14,2026-08-10,Rare
-50.248,-9.248,2025-09-14,2026-08-10,Rare
"""
    expected_train_csv = """longitude,latitude,start_date,end_date,label
-70.449,-9.249,2025-09-14,2026-08-10,Alpha
-70.448,-9.248,2025-09-14,2026-08-10,Alpha
-70.447,-9.247,2025-09-14,2026-08-10,Alpha
-70.446,-9.246,2025-09-14,2026-08-10,Alpha
-70.445,-9.245,2025-09-14,2026-08-10,Alpha
-70.4,-9.25,2025-09-14,2026-08-10,Beta
-70.399,-9.249,2025-09-14,2026-08-10,Beta
-70.398,-9.248,2025-09-14,2026-08-10,Beta
-70.397,-9.247,2025-09-14,2026-08-10,Beta
-70.396,-9.246,2025-09-14,2026-08-10,Beta
-45.25,-9.25,2025-09-14,2026-08-10,Gamma
-45.249,-9.249,2025-09-14,2026-08-10,Gamma
-45.248,-9.248,2025-09-14,2026-08-10,Gamma
-44.75,-9.25,2025-09-14,2026-08-10,Gamma
-44.749,-9.249,2025-09-14,2026-08-10,Gamma
-45.199,-9.249,2025-09-14,2026-08-10,Delta
-45.198,-9.248,2025-09-14,2026-08-10,Delta
-44.7,-9.25,2025-09-14,2026-08-10,Delta
-44.699,-9.249,2025-09-14,2026-08-10,Delta
-44.698,-9.248,2025-09-14,2026-08-10,Delta
-50.25,-9.25,2025-09-14,2026-08-10,Rare
-50.249,-9.249,2025-09-14,2026-08-10,Rare
-50.248,-9.248,2025-09-14,2026-08-10,Rare
"""
    expected_holdout_csv = """longitude,latitude,start_date,end_date,label
-70.45,-9.25,2025-09-14,2026-08-10,Alpha
-70.395,-9.245,2025-09-14,2026-08-10,Beta
-44.748,-9.248,2025-09-14,2026-08-10,Gamma
-45.2,-9.25,2025-09-14,2026-08-10,Delta
"""

    frame = pd.read_csv(StringIO(fixture_csv))
    train, holdout = spatial_train_holdout_split(frame, seed=19)

    assert train.to_csv(index=False).encode() == expected_train_csv.encode()
    assert holdout.to_csv(index=False).encode() == expected_holdout_csv.encode()
