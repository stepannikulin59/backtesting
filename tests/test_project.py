from pathlib import Path
import tempfile
import unittest

import pandas as pd

import backtest
import klines_extended


def make_kline_rows(start_ms: int, count: int, step_ms: int = 60_000) -> list[list[str]]:
    rows = []
    for offset in range(count):
        timestamp = start_ms - offset * step_ms
        base = 100 + offset
        rows.append(
            [
                str(timestamp),
                str(base),
                str(base + 1),
                str(base - 1),
                str(base + 0.5),
                "10",
                "1000",
            ]
        )
    return rows


class FakeSession:
    def __init__(self, responses: list[list[list[str]]]):
        self.responses = responses
        self.calls = []

    def get_kline(self, **kwargs):
        self.calls.append(kwargs)
        rows = self.responses.pop(0) if self.responses else []
        return {"retCode": 0, "result": {"list": rows}}


class FetchTests(unittest.TestCase):
    def test_fetch_klines_uses_pagination_with_end_parameter(self):
        newest_page = make_kline_rows(1_700_000_000_000, 1000)
        older_page = make_kline_rows(1_700_000_000_000 - 1000 * 60_000, 500)
        session = FakeSession([newest_page, older_page])

        df = klines_extended.fetch_klines(
            session,
            symbol="BTCUSDT",
            interval="15",
            total_candles=1500,
            category="linear",
        )

        self.assertEqual(len(df), 1500)
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertEqual(session.calls[0]["limit"], 1000)
        self.assertEqual(session.calls[1]["limit"], 500)
        self.assertEqual(session.calls[1]["end"], int(newest_page[-1][0]) - 1)

    def test_validate_user_settings_rejects_invalid_interval(self):
        with self.assertRaises(klines_extended.ProjectError):
            klines_extended.validate_user_settings("BTCUSDT", "2", 100, "linear")


class BacktestTests(unittest.TestCase):
    def test_validate_strategy_settings_rejects_bad_sma_order(self):
        with self.assertRaises(backtest.ProjectError):
            backtest.validate_strategy_settings(
                initial_cash=1000,
                leverage=2,
                commission=0.001,
                fast_sma=20,
                slow_sma=10,
                rsi_period=14,
                rsi_oversold=30,
                rsi_overbought=70,
            )

    def test_load_market_data_requires_existing_file(self):
        with self.assertRaises(backtest.ProjectError):
            backtest.load_market_data(Path("/tmp/definitely-missing-latest_klines.parquet"))

    def test_load_market_data_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad.parquet"
            pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=5), "Open": [1, 2, 3, 4, 5]}).to_parquet(path)

            with self.assertRaises(backtest.ProjectError):
                backtest.load_market_data(path)

    def test_calculate_rsi_returns_expected_length(self):
        values = pd.Series(range(1, 31), dtype="float64").to_numpy()
        rsi = backtest.calculate_rsi(values, 14)

        self.assertEqual(len(rsi), len(values))
        self.assertTrue(pd.isna(rsi[:13]).all())


if __name__ == "__main__":
    unittest.main()
