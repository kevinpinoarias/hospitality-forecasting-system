"""
The chat's replies that need no LLM: the two-week forecast when only the agent fails, and the seasonal baseline when
the forecasting API is down too. The baseline and last-year rules are copies (the assistant's image has no pandas and
no API code), so they are checked here against the originals.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.assistant import offline_reply as offline
from src.config import CONFIG

TODAY = dt.date(2026, 12, 18)  # the two weeks hold Christmas Day, and end on 31 December


def fake_api(monkeypatch, note=None):
    calls = []

    def get_forecast_range(start, end, model_version=None):
        calls.append((start, end, model_version))
        first = dt.date.fromisoformat(start)
        days = [first + dt.timedelta(days=i) for i in range((dt.date.fromisoformat(end) - first).days + 1)]
        return {"results": [
            {"date": d.isoformat(), "is_known_closure_day": (d.month, d.day) == (12, 25),
             "predictions": {"best_estimate": 10000.4 + i, "dry_scenario": 1.0, "heavy_rain_scenario": 2.0}, "model_version_note": note}
            for i, d in enumerate(days)
        ]}

    monkeypatch.setattr(offline, "get_forecast_range", get_forecast_range)
    return calls


def api_down(*args, **kwargs):
    raise ConnectionError("down")


def table_rows(text: str) -> list[list[str]]:
    return [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")][2:]


def test_the_forecast_covers_two_weeks_from_the_day_of_the_request(monkeypatch):
    calls = fake_api(monkeypatch)
    rows = table_rows(offline.offline_reply(TODAY, "standard"))
    assert calls == [("2026-12-18", "2026-12-31", None)]
    assert len(rows) == 14 and rows[0] == ["Fri 18 Dec", "£10,000"] and rows[-1][0] == "Thu 31 Dec"


def test_the_forecast_reply_holds_only_the_models_figures_and_shows_a_closed_day_as_closed(monkeypatch):
    fake_api(monkeypatch)
    text = offline.offline_reply(TODAY)
    assert ["Fri 25 Dec", "Closed"] in table_rows(text)
    assert "last year" not in text and "usual" not in text.lower()


def test_the_model_picked_in_the_chat_is_used_and_named(monkeypatch):
    calls = fake_api(monkeypatch, note="cannot answer")
    text = offline.offline_reply(TODAY, "v1.14")
    assert calls[0][2] == "v1.14" and "v1.14, a version still being tested" in text and "use the standard model" in text


def test_with_the_api_down_the_baseline_is_shown_and_never_called_a_forecast(monkeypatch):
    monkeypatch.setattr(offline, "get_forecast_range", api_down)
    text = offline.offline_reply(TODAY)
    rows = table_rows(text)
    assert "these are not forecasts" in text and len(rows) == 14
    assert next(r for r in rows if r[0] == "Fri 25 Dec")[1] == "Closed"


def test_last_week_appears_when_known_and_its_absence_is_explained(monkeypatch):
    history = {dt.date(2024, 1, 2) + dt.timedelta(days=i): 1000.0 + i for i in range(1040)}
    monkeypatch.setattr(offline, "sales_history", lambda: history)
    latest = max(history)
    recent = offline.baseline_reply(latest + dt.timedelta(days=1))
    assert "Same day last week" in recent
    rows = table_rows(recent)
    assert rows[0][3] == f"£{history[latest - dt.timedelta(days=6)]:,.0f}" and rows[-1][3] == "-"
    old = offline.baseline_reply(latest + dt.timedelta(days=30))
    assert "Same day last week" not in old and "last week's sales can't be shown" in old


def test_last_year_is_the_same_day_the_api_uses():
    from src.api.history import equivalent_weekday_last_year

    for i in range(1500):
        day = dt.date(2025, 1, 1) + dt.timedelta(days=i)
        assert offline.same_day_last_year(day) == equivalent_weekday_last_year(day)


def test_the_closed_days_are_the_pipelines():
    from src.preprocessing.build_daily_sales import KNOWN_CLOSURE_MONTH_DAYS

    assert offline.CLOSED_MONTH_DAYS == set(KNOWN_CLOSURE_MONTH_DAYS)


def test_the_baseline_is_the_apis_seasonal_median():
    import pandas as pd

    from src.features.serving_features import DAYS_IN_YEAR, seasonal_medians

    assert offline.DAYS_IN_YEAR == DAYS_IN_YEAR
    history = offline.sales_history()
    frame = pd.DataFrame({"date": pd.to_datetime(list(history)), "total_sales": list(history.values())})
    days = [dt.date(2026, 11, 2) + dt.timedelta(days=i) for i in range(366)]
    expected = seasonal_medians(frame, days, "total_sales")
    assert [offline.seasonal_baseline(d, history) for d in days] == pytest.approx(list(expected))


@pytest.mark.skipif(not CONFIG.path("engineered_features").exists(), reason="needs the pipeline's features file")
def test_the_sales_copy_is_up_to_date():
    """Failing after new data? Run `python -m src.evaluation.assistant_sales_history` and commit the file."""
    import json

    from src.evaluation.assistant_sales_history import daily_sales

    assert json.loads(offline.HISTORY_PATH.read_text(encoding="utf-8")) == pytest.approx(daily_sales())
