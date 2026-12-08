"""
What the chat answers when the agent cannot: a reply written by code, with no LLM.

The LLM only writes the sentences; the numbers come from the forecasting API, a separate service. So when every
Gemini model fails the forecast is still there, and the chat shows it (Kevin, 8 December 2026):

1. The agent failed, the forecasting API works: the model's forecast for the next two weeks, and nothing else.
2. The forecasting API is down too: the seasonal baseline for the same two weeks, with the sales of the same day
   last year and last week as context, from the copy of the sales history in this folder (sales_history.json).

The two weeks always start on the day of the request. Nothing here tries to understand the question: without an
LLM, "how accurate was Saturday?" and "what's the forecast for Saturday?" cannot be told apart safely.

This module may not import pandas or anything outside src/assistant/ (the assistant's image holds nothing else), so
the baseline and last-year rules are written out again; tests/test_offline_reply.py checks them against the API's
(src/features/serving_features.py, src/api/history.py). `python -m src.evaluation.assistant_sales_history` rewrites
the sales copy after new data, and the same tests fail if it is forgotten.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import statistics
from pathlib import Path

from src.assistant.tools import get_forecast_range

DAYS = 14
HISTORY_PATH = Path(__file__).with_name("sales_history.json")
CLOSED_MONTH_DAYS = {(12, 25), (1, 1)}  # Christmas Day and New Year's Day
BASELINE_WINDOW_DAYS = 10
DAYS_IN_YEAR = 365.25


@functools.lru_cache(maxsize=1)
def sales_history() -> dict[dt.date, float]:
    """Real daily sales, without the closed days (their 0 is not a day's trading)."""
    raw = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    days = {dt.date.fromisoformat(day): sales for day, sales in raw.items()}
    return {day: sales for day, sales in days.items() if not is_closed(day)}


def is_closed(day: dt.date) -> bool:
    return (day.month, day.day) in CLOSED_MONTH_DAYS


def seasonal_baseline(day: dt.date, history: dict[dt.date, float]) -> float:
    """The median sales on the same weekday at the same time of year (within 10 days; wider if under 3 match)."""
    def distance(other: dt.date) -> float:
        gap = abs(other.timetuple().tm_yday - day.timetuple().tm_yday)
        return min(gap, DAYS_IN_YEAR - gap)

    same_weekday = [(distance(d), sales) for d, sales in history.items() if d.weekday() == day.weekday()]
    for window in (BASELINE_WINDOW_DAYS, BASELINE_WINDOW_DAYS * 2, BASELINE_WINDOW_DAYS * 4):
        match = [sales for gap, sales in same_weekday if gap <= window]
        if len(match) >= 3:
            return statistics.median(match)
    return statistics.median(sales for _, sales in same_weekday)


def same_day_last_year(day: dt.date) -> dt.date:
    """The same weekday at the same place in the month a year earlier (the 2nd Saturday of December), not 365 days ago."""
    first = dt.date(day.year - 1, day.month, 1)
    result = first + dt.timedelta(days=(day.weekday() - first.weekday()) % 7, weeks=(day.day - 1) // 7)
    return result if result.month == day.month else result - dt.timedelta(weeks=1)


def _day(day: dt.date) -> str:
    return f"{day:%a} {day.day} {day:%b}"


def _pounds(value: float | None) -> str:
    return "-" if value is None else f"£{value:,.0f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def forecast_reply(today: dt.date, model_version: str | None = None) -> str:
    """The model's forecast for the next two weeks. Raises if the forecasting API does not answer."""
    end = today + dt.timedelta(days=DAYS - 1)
    chosen = None if model_version in (None, "", "standard") else model_version
    results = get_forecast_range(today.isoformat(), end.isoformat(), chosen)["results"]
    rows = [
        [_day(dt.date.fromisoformat(r["date"])), "Closed" if r["is_known_closure_day"] else _pounds(r["predictions"]["best_estimate"])]
        for r in results
    ]
    text = (
        "Sorry, I couldn't write a proper answer to that just now. The sales forecast itself is working, so here it "
        "is for the next two weeks:\n\n" + _table(["Day", "Forecast sales"], rows)
    )
    if chosen:
        fell_back = any(r.get("model_version_note") for r in results)
        text += f"\n\nThese figures come from {chosen}, a version still being tested"
        text += "; days it could not answer use the standard model." if fell_back else "."
    return text + "\n\nPlease ask again in a few minutes for a full answer."


def baseline_reply(today: dt.date) -> str:
    """The seasonal baseline for the next two weeks, with last year's and last week's sales where they are known."""
    history = sales_history()
    days = [today + dt.timedelta(days=i) for i in range(DAYS)]
    last_week = {d: history.get(d - dt.timedelta(days=7)) for d in days}
    show_last_week = any(v is not None for v in last_week.values())

    rows = []
    for d in days:
        row = [_day(d), "Closed" if is_closed(d) else _pounds(seasonal_baseline(d, history)), _pounds(history.get(same_day_last_year(d)))]
        rows.append(row + [_pounds(last_week[d])] if show_last_week else row)
    header = ["Day", "Usual sales", "Same day last year"] + (["Same day last week"] if show_last_week else [])

    latest = max(history)
    text = (
        "I can't reach the forecasting service right now, so **these are not forecasts**. They are the usual sales for "
        "each weekday at this time of year, with what was actually sold before:\n\n" + _table(header, rows)
        + f"\n\nThe sales records I have here go up to {latest.day} {latest:%B %Y}"
    )
    text += "." if show_last_week else ", so last week's sales can't be shown."
    return text + " Please ask again in a few minutes for a real forecast."


def offline_reply(today: dt.date, model_version: str | None = None) -> str:
    """The forecast if the forecasting API answers, otherwise the seasonal baseline."""
    try:
        return forecast_reply(today, model_version)
    except Exception:
        return baseline_reply(today)
