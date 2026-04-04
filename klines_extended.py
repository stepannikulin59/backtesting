#!/usr/bin/env python3
"""Загрузка свечей Bybit в единый parquet-файл для бэктеста."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from pybit.unified_trading import HTTP


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "latest_klines.parquet"
AVAILABLE_INTERVALS = ("1", "3", "5", "15", "30", "60", "120", "240", "360", "720", "D", "W", "M")
AVAILABLE_CATEGORIES = ("linear", "inverse", "spot")
BYBIT_MAX_LIMIT = 1000

# ===== USER SETTINGS =====
SYMBOL = "BTCUSDT"
INTERVAL = "15"
TOTAL_CANDLES = 2000
CATEGORY = "linear"
# =========================


class ProjectError(Exception):
    """Понятная пользователю ошибка проекта."""


def validate_user_settings(symbol: str, interval: str, total_candles: int, category: str) -> None:
    checks = [
        (symbol and isinstance(symbol, str), "SYMBOL должен быть непустой строкой."),
        (interval in AVAILABLE_INTERVALS, f"INTERVAL должен быть одним из: {', '.join(AVAILABLE_INTERVALS)}."),
        (total_candles > 0, "TOTAL_CANDLES должен быть больше нуля."),
        (category in AVAILABLE_CATEGORIES, f"CATEGORY должен быть одним из: {', '.join(AVAILABLE_CATEGORIES)}."),
    ]
    for condition, error_msg in checks:
        if not condition:
            raise ProjectError(error_msg)


def normalize_klines(rows: list[list[str]]) -> pd.DataFrame:
    trimmed_rows = [row[:6] for row in rows]
    df = pd.DataFrame(trimmed_rows, columns=["startTime", "Open", "High", "Low", "Close", "Volume"])
    df = df.iloc[::-1].reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["startTime"].astype("int64"), unit="ms", utc=True)
    df["Date"] = df["Date"].dt.tz_localize(None)

    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if df[numeric_cols].isna().any().any():
        raise ProjectError("Bybit вернул свечи с некорректными числовыми значениями.")

    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].set_index("Date")
    return df


def fetch_klines(
    session: HTTP,
    *,
    symbol: str,
    interval: str,
    total_candles: int,
    category: str,
) -> pd.DataFrame:
    all_rows: list[list[str]] = []
    end: int | None = None

    while len(all_rows) < total_candles:
        limit = min(BYBIT_MAX_LIMIT, total_candles - len(all_rows))
        params = {
            "category": category,
            "symbol": symbol,
            "interval": interval,
            "limit": limit,
        }
        if end is not None:
            params["end"] = end

        try:
            response = session.get_kline(**params)
        except Exception as exc:  # pragma: no cover - зависит от сети и Bybit
            raise ProjectError(f"Не удалось получить свечи от Bybit: {exc}") from exc

        if response.get("retCode") != 0:
            raise ProjectError(
                f"Bybit вернул ошибку {response.get('retCode')}: {response.get('retMsg', 'unknown error')}"
            )

        rows = response.get("result", {}).get("list", [])
        if not rows:
            break

        all_rows.extend(rows)
        oldest_start = int(rows[-1][0])
        end = oldest_start - 1

    if not all_rows:
        raise ProjectError("Bybit не вернул ни одной свечи по заданным параметрам.")

    return normalize_klines(all_rows[:total_candles])


def save_market_data(df: pd.DataFrame, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_file, engine="pyarrow", compression="snappy", index=True)


def main() -> None:
    validate_user_settings(SYMBOL, INTERVAL, TOTAL_CANDLES, CATEGORY)

    session = HTTP()
    df = fetch_klines(
        session,
        symbol=SYMBOL,
        interval=INTERVAL,
        total_candles=TOTAL_CANDLES,
        category=CATEGORY,
    )
    save_market_data(df, OUTPUT_FILE)

    print("Свечи успешно сохранены.")
    print(f"Инструмент: {SYMBOL}")
    print(f"Таймфрейм: {INTERVAL}")
    print(f"Категория: {CATEGORY}")
    print(f"Количество свечей: {len(df)}")
    print(f"Файл: {OUTPUT_FILE.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except ProjectError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
