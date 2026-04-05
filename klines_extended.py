#!/usr/bin/env python3
"""Загрузка свечей Bybit в единый parquet-файл для бэктеста."""

from pathlib import Path
import sys

import pandas as pd
from pybit.unified_trading import HTTP


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "latest_klines.parquet"
AVAILABLE_INTERVALS = (
    "1", "3", "5", "15", "30", "60", "120", "240", "360", "720", "D", "W", "M"
)
AVAILABLE_CATEGORIES = ("linear", "inverse", "spot")
BYBIT_MAX_LIMIT = 1000

# ===== USER SETTINGS =====
SYMBOL = "BTCUSDT"
INTERVAL = "15"
TOTAL_CANDLES = 2000
CATEGORY = "linear"
# =========================


def validate_user_settings(symbol: str, interval: str,
                           total_candles: int, category: str) -> None:
    if error := next((msg for cond, msg in (
        (symbol and isinstance(symbol, str), "Symbol must be string"),
        (interval in AVAILABLE_INTERVALS, f"Interval in {AVAILABLE_INTERVALS}"),
        (total_candles > 0, "Total candles > 0"),
        (category in AVAILABLE_CATEGORIES, f"Category in {AVAILABLE_CATEGORIES}"),
    ) if not cond), None):
        raise ValueError(error)


def normalize_klines(rows: list[list[str]]) -> pd.DataFrame:
    df = pd.DataFrame(
        (row[:6] for row in rows),
        columns=["startTime", "Open", "High", "Low", "Close", "Volume"],
    )
    df = df.iloc[::-1].reset_index(drop=True)
    numeric = ["Open", "High", "Low", "Close", "Volume"]
    df["Date"] = pd.to_datetime(
        df.pop("startTime").astype("int64"), unit="ms", utc=True
    ).dt.tz_localize(None)
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    if df[numeric].isna().any().any():
        raise ValueError("Invalid numeric values from Bybit")
    return df.set_index("Date")


def fetch_klines(session: HTTP, *, symbol: str, interval: str,
                 total_candles: int, category: str) -> pd.DataFrame:
    all_rows, end = [], None
    while len(all_rows) < total_candles:
        limit = min(BYBIT_MAX_LIMIT, total_candles - len(all_rows))
        params = {"category": category, "symbol": symbol,
                  "interval": interval, "limit": limit}
        if end is not None:
            params["end"] = end
        try:
            resp = session.get_kline(**params)
        except Exception as exc:
            raise RuntimeError(f"Bybit error: {exc}") from exc
        if resp.get("retCode") != 0:
            raise RuntimeError(f"Bybit returned error {resp.get('retCode')}")
        rows = resp.get("result", {}).get("list") or []
        if not rows:
            break
        all_rows.extend(rows)
        end = int(rows[-1][0]) - 1
    if not all_rows:
        raise RuntimeError("No data from Bybit")
    return normalize_klines(all_rows[:total_candles])


def save_market_data(df: pd.DataFrame, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_file, engine="pyarrow", compression="snappy", index=True)


def main() -> None:
    validate_user_settings(SYMBOL, INTERVAL, TOTAL_CANDLES, CATEGORY)
    session = HTTP()
    df = fetch_klines(session, symbol=SYMBOL, interval=INTERVAL,
                      total_candles=TOTAL_CANDLES, category=CATEGORY)
    save_market_data(df, OUTPUT_FILE)
    print(f"Downloaded: {len(df)} {SYMBOL} candles")
    print(f"File: {OUTPUT_FILE.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
