import json

import numpy as np
from PIL import Image

from agro_predictor.timelapse.annotate import (
    CounterSeries,
    _format_counter_text,
    counter_value,
    load_counter,
    overlay_boundaries,
    stamp_counter,
    stamp_month,
)


def test_load_counter_handles_missing_and_existing_files(tmp_path):
    path = tmp_path / "counter.json"
    assert load_counter(path) is None

    path.write_text(
        json.dumps(
            {
                "label": "Restored area",
                "unit": "ha",
                "values": {"2001": 1200, "2002-06": 3456.5},
            }
        ),
        encoding="utf-8",
    )

    assert load_counter(path) == CounterSeries(
        label="Restored area",
        unit="ha",
        values={"2001": 1200.0, "2002-06": 3456.5},
    )


def test_counter_value_is_a_lexicographic_step_function():
    series = CounterSeries(
        label="Area",
        unit="ha",
        values={"2001": 1000, "2002-06": 2500, "2003": 5000},
    )

    assert counter_value(series, "2002-06") == 2500
    assert counter_value(series, "2002-11") == 2500
    assert counter_value(series, "2000-12") is None


def test_counter_format_uses_thousands_separators():
    series = CounterSeries(label="Area", unit="ha", values={})
    assert _format_counter_text(series, 1234567.4) == "Area: 1,234,567 ha"


def test_stamp_month_changes_pixels_in_top_left_region():
    img = Image.new("RGB", (320, 180), (40, 50, 60))
    before = np.array(img)

    stamp_month(img, "2003-07")

    after = np.array(img)
    assert not np.array_equal(after[:60, :180], before[:60, :180])
    assert np.array_equal(after[90:, 200:], before[90:, 200:])


def test_stamp_counter_changes_pixels_in_bottom_left_region():
    img = Image.new("RGB", (400, 180), (40, 50, 60))
    before = np.array(img)
    series = CounterSeries(label="Restored", unit="ha", values={"2003": 1234567})

    stamp_counter(img, "2003-07", series)

    after = np.array(img)
    assert not np.array_equal(after[120:, :250], before[120:, :250])
    assert np.array_equal(after[:80, 250:], before[:80, 250:])


def test_overlay_boundaries_changes_only_selected_pixels():
    img = Image.new("RGB", (8, 6), (10, 20, 30))
    alpha = np.zeros((6, 8), dtype=np.uint8)
    alpha[2, 3:6] = 255
    before = np.array(img)

    overlay_boundaries(img, alpha)

    after = np.array(img)
    assert np.all(after[alpha > 0] != before[alpha > 0])
    assert np.array_equal(after[alpha == 0], before[alpha == 0])
