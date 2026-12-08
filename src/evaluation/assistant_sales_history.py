"""
Writes the chat assistant's own copy of the daily sales (src/assistant/sales_history.json), which it uses only when
the forecasting API is down (src/assistant/offline_reply.py). The assistant's image holds no other data.

Run it after new sales data has been through the pipeline; tests/test_offline_reply.py fails if the copy is stale.

Usage:
    python -m src.evaluation.assistant_sales_history
"""

from __future__ import annotations

import json

import pandas as pd

from src.assistant.offline_reply import HISTORY_PATH
from src.config import CONFIG


def daily_sales() -> dict[str, float]:
    df = pd.read_csv(CONFIG.path("engineered_features"), usecols=["date", "total_sales"], parse_dates=["date"])
    df = df.dropna().sort_values("date")
    return {d.date().isoformat(): round(float(s), 2) for d, s in zip(df["date"], df["total_sales"])}


def main() -> None:
    sales = daily_sales()
    HISTORY_PATH.write_text(json.dumps(sales, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"{HISTORY_PATH.name}: {len(sales)} days, {min(sales)} to {max(sales)}")


if __name__ == "__main__":
    main()
