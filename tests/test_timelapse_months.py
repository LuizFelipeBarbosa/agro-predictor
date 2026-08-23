from datetime import date

from agro_predictor.timelapse.months import composite_dates_for_month, month_range


def test_collection_start_clamps_first_month():
    assert composite_dates_for_month("2000-02") == [date(2000, 2, 18)]


def test_non_leap_year_months_follow_restarted_day_of_year_grid():
    assert composite_dates_for_month("2001-01") == [date(2001, 1, 1), date(2001, 1, 17)]
    assert composite_dates_for_month("2001-10") == [date(2001, 10, 16)]


def test_leap_year_shifts_dates_after_february():
    assert composite_dates_for_month("2004-10") == [date(2004, 10, 15), date(2004, 10, 31)]


def test_month_range_is_inclusive():
    assert month_range("2000-02", "2000-04") == ["2000-02", "2000-03", "2000-04"]


def test_month_range_crosses_year_boundary():
    assert month_range("2000-11", "2001-02") == [
        "2000-11",
        "2000-12",
        "2001-01",
        "2001-02",
    ]


def test_each_complete_calendar_year_has_23_composites():
    for year in (2001, 2004):
        months = month_range(f"{year}-01", f"{year}-12")
        assert sum(len(composite_dates_for_month(month)) for month in months) == 23
