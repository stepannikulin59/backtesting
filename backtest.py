#!/usr/bin/env python3
"""Учебный бэктест на последних выгруженных свечах."""

from pathlib import Path
import sys
import warnings

from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
MARKET_DATA_FILE = ROOT_DIR / "data" / "latest_klines.parquet"
REPORTS_DIR = ROOT_DIR / "reports"
TRADES_FILE = REPORTS_DIR / "trades.csv"
PLOT_FILE = REPORTS_DIR / "plot.html"
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")

# ===== USER SETTINGS =====
INITIAL_CASH = 150_000
LEVERAGE = 3
COMMISSION = 0.001
FAST_SMA = 10
SLOW_SMA = 12
RSI_PERIOD = 7
RSI_OVERSOLD = 45
RSI_OVERBOUGHT = 55
GENERATE_PLOT = True
USE_OPTIMIZER = False
FAST_SMA_CANDIDATES = (6, 8, 10, 12)
SLOW_SMA_CANDIDATES = (12, 16, 20, 24)
RSI_PERIOD_CANDIDATES = (7, 10, 14)
RSI_OVERSOLD_CANDIDATES = (35, 40, 45)
RSI_OVERBOUGHT_CANDIDATES = (55, 60, 65)
# =========================


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def validate_strategy_settings(
    *,
    initial_cash: float,
    leverage: float,
    commission: float,
    fast_sma: int,
    slow_sma: int,
    rsi_period: int,
    rsi_oversold: float,
    rsi_overbought: float,
) -> None:
    checks = [
        (initial_cash > 0, "INITIAL_CASH > 0"),
        (leverage > 0, "LEVERAGE > 0"),
        (commission >= 0, "COMMISSION >= 0"),
        (fast_sma > 0 and slow_sma > 0, "SMA > 0"),
        (fast_sma < slow_sma, "FAST_SMA < SLOW_SMA"),
        (rsi_period > 0, "RSI_PERIOD > 0"),
        (0 <= rsi_oversold <= 100 and 0 <= rsi_overbought <= 100,
         "RSI levels [0, 100]"),
        (rsi_oversold < rsi_overbought, "RSI_OVERSOLD < RSI_OVERBOUGHT"),
    ]
    if error := next((msg for cond, msg in checks if not cond), None):
        raise ValueError(error)


def validate_optimizer_settings() -> None:
    for name, valid in (
        ("FAST_SMA_CANDIDATES", FAST_SMA_CANDIDATES and min(FAST_SMA_CANDIDATES) > 0),
        ("SLOW_SMA_CANDIDATES", SLOW_SMA_CANDIDATES and min(SLOW_SMA_CANDIDATES) > 0),
        ("RSI_PERIOD_CANDIDATES", RSI_PERIOD_CANDIDATES and min(RSI_PERIOD_CANDIDATES) > 0),
        (
            "RSI_OVERSOLD_CANDIDATES",
            RSI_OVERSOLD_CANDIDATES and min(RSI_OVERSOLD_CANDIDATES) >= 0,
        ),
        (
            "RSI_OVERBOUGHT_CANDIDATES",
            RSI_OVERBOUGHT_CANDIDATES and max(RSI_OVERBOUGHT_CANDIDATES) <= 100,
        ),
    ):
        if not valid:
            raise ValueError(f"{name} invalid")
    if not any(f < s for f in FAST_SMA_CANDIDATES for s in SLOW_SMA_CANDIDATES):
        raise ValueError("No valid SMA combinations")


def simple_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period).mean().to_numpy()


def calculate_rsi(values: np.ndarray, period: int) -> np.ndarray:
    s = pd.Series(values, dtype="float64")
    delta = s.diff()
    gains, losses = delta.clip(lower=0.0), -delta.clip(upper=0.0)
    alpha = 1 / period
    avg_gain = gains.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0).where(avg_gain != 0, 0.0)
    rsi[(avg_gain == 0) & (avg_loss == 0)] = 50.0
    return rsi.to_numpy()


def crossed_level(values: np.ndarray, level: float, direction: str) -> bool:
    if len(values) < 2:
        return False
    prev, curr = values[-2], values[-1]
    if pd.isna(prev) or pd.isna(curr):
        return False
    return (prev <= level < curr) if direction == "up" else (prev >= level > curr)


def required_minimum_bars() -> int:
    slow = max(SLOW_SMA_CANDIDATES) if USE_OPTIMIZER else SLOW_SMA
    rsi = max(RSI_PERIOD_CANDIDATES) if USE_OPTIMIZER else RSI_PERIOD
    return max(slow, rsi) + 2


def load_market_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {display_path(path)}. Run: make fetch"
        )
    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(f"Cannot read {display_path(path)}: {exc}") from exc

    if "Date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.set_index("Date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as exc:
            raise ValueError("Index must contain date/time") from exc

    if missing := [column for column in REQUIRED_COLUMNS if column not in df.columns]:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    data = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    data = data[~data.index.duplicated(keep="last")].sort_index().apply(
        pd.to_numeric, errors="coerce"
    )
    if data.isna().any().any():
        raise ValueError("Invalid data")

    min_bars = required_minimum_bars()
    if len(data) < min_bars:
        raise ValueError(f"Need {min_bars} bars, got {len(data)}")
    return data


class SmaRsiStrategy(Strategy):
    fast_sma = FAST_SMA
    slow_sma = SLOW_SMA
    rsi_period = RSI_PERIOD
    rsi_oversold = RSI_OVERSOLD
    rsi_overbought = RSI_OVERBOUGHT

    def init(self) -> None:
        self.fast_ma = self.I(simple_moving_average, self.data.Close,
                              self.fast_sma, name=f"SMA {self.fast_sma}")
        self.slow_ma = self.I(simple_moving_average, self.data.Close,
                              self.slow_sma, name=f"SMA {self.slow_sma}")
        self.rsi = self.I(calculate_rsi, self.data.Close, self.rsi_period,
                          name=f"RSI {self.rsi_period}", overlay=False)

    def next(self) -> None:
        action = None
        if crossover(self.fast_ma, self.slow_ma) and crossed_level(self.rsi, self.rsi_oversold, "up"):
            action = self.buy
        elif crossover(self.slow_ma, self.fast_ma) and crossed_level(self.rsi, self.rsi_overbought, "down"):
            action = self.sell
        if action:
            if self.position:
                self.position.close()
            action()


def save_trade_report(stats: pd.Series, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if (trades := stats.get("_trades")) is None:
        raise RuntimeError("No trades data")
    trades.to_csv(output_file, index=False)


def save_plot(backtest: Backtest, stats: pd.Series,
              output_file: Path) -> None:
    try:
        backtest.plot(results=stats, filename=str(output_file),
                      open_browser=True)
    except Exception as exc:
        raise RuntimeError(f"Cannot save plot: {exc}") from exc


def optimization_score(stats: pd.Series) -> float:
    trades = stats.get("# Trades", 0)
    ret = stats.get("Return [%]", float("-inf"))
    if pd.isna(trades) or trades <= 0:
        return -1_000_000.0
    return float(trades) * 1000 + float(ret if not pd.isna(ret) else -float("inf"))


def build_backtest(market_data: pd.DataFrame) -> Backtest:
    return Backtest(market_data, SmaRsiStrategy, cash=INITIAL_CASH,
                    commission=COMMISSION, margin=1 / LEVERAGE,
                    hedging=False, trade_on_close=False,
                    finalize_trades=True)


def optimize_strategy(backtest: Backtest) -> pd.Series:
    with warnings.catch_warnings():
        for category, message in (
            (UserWarning, "Searching for best of .* configurations."),
            (RuntimeWarning, "If you want to use multi-process optimization.*"),
        ):
            warnings.filterwarnings("ignore", message=message, category=category)
        return backtest.optimize(
            fast_sma=FAST_SMA_CANDIDATES,
            slow_sma=SLOW_SMA_CANDIDATES,
            rsi_period=RSI_PERIOD_CANDIDATES,
            rsi_oversold=RSI_OVERSOLD_CANDIDATES,
            rsi_overbought=RSI_OVERBOUGHT_CANDIDATES,
            maximize=optimization_score,
            constraint=lambda params: params.fast_sma < params.slow_sma
            and params.rsi_oversold < params.rsi_overbought,
        )


def print_summary(stats: pd.Series, market_data: pd.DataFrame) -> None:
    s = stats.get("_strategy")
    print("Results:")
    print(f"  Files: {display_path(MARKET_DATA_FILE)} -> {display_path(TRADES_FILE)}")
    print(f"  Period: {market_data.index[0]} to {market_data.index[-1]}")
    print(
        f"  Params: FAST_SMA={getattr(s, 'fast_sma', FAST_SMA)}, "
        f"SLOW_SMA={getattr(s, 'slow_sma', SLOW_SMA)}, "
        f"RSI={getattr(s, 'rsi_period', RSI_PERIOD)}"
    )
    print("\nStats:")
    for k in ("Return [%]", "# Trades", "Win Rate [%]", "Max. Drawdown [%]", "Sharpe Ratio"):
        print(f"  {k}: {stats.get(k)}")
    if GENERATE_PLOT:
        print(f"  Plot: {display_path(PLOT_FILE)}")


def main() -> None:
    validate_strategy_settings(initial_cash=INITIAL_CASH, leverage=LEVERAGE,
                               commission=COMMISSION, fast_sma=FAST_SMA,
                               slow_sma=SLOW_SMA, rsi_period=RSI_PERIOD,
                               rsi_oversold=RSI_OVERSOLD,
                               rsi_overbought=RSI_OVERBOUGHT)
    if USE_OPTIMIZER:
        validate_optimizer_settings()
    market_data = load_market_data(MARKET_DATA_FILE)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    backtest = build_backtest(market_data)
    stats = (optimize_strategy(backtest) if USE_OPTIMIZER else backtest.run())
    save_trade_report(stats, TRADES_FILE)
    if GENERATE_PLOT:
        save_plot(backtest, stats, PLOT_FILE)
    print_summary(stats, market_data)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
