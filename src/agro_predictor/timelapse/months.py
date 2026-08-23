"""Calendar helpers for monthly MOD13Q1 composites."""

from datetime import date, timedelta

COLLECTION_START = date(2000, 2, 18)
COMPOSITES_PER_YEAR = 23
COMPOSITE_INTERVAL_DAYS = 16


def _month_start(month: str) -> date:
    try:
        value = date.fromisoformat(f"{month}-01")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid month {month!r}; expected YYYY-MM") from error
    if value.strftime("%Y-%m") != month:
        raise ValueError(f"Invalid month {month!r}; expected YYYY-MM")
    return value


def month_range(start: str, end: str) -> list[str]:
    """Return an inclusive sequence of calendar months."""
    current = _month_start(start)
    final = _month_start(end)
    months = []
    while current <= final:
        months.append(current.strftime("%Y-%m"))
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)
    return months


def composite_dates_for_month(month: str) -> list[date]:
    """Return MOD13Q1 composite start dates within a calendar month."""
    start = _month_start(month)
    if start.month == 12:
        end = date(start.year + 1, 1, 1)
    else:
        end = date(start.year, start.month + 1, 1)

    year_start = date(start.year, 1, 1)
    composites = (
        year_start + timedelta(days=index * COMPOSITE_INTERVAL_DAYS)
        for index in range(COMPOSITES_PER_YEAR)
    )
    return [value for value in composites if start <= value < end and value >= COLLECTION_START]
