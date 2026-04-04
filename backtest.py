#!/usr/bin/env python3
"""Учебный бэктест на последних выгруженных свечах."""

from __future__ import annotations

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


class ProjectError(Exception):
    """Понятная пользователю ошибка проекта."""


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
        (initial_cash > 0, "INITIAL_CASH должен быть больше нуля."),
        (leverage > 0, "LEVERAGE должен быть больше нуля."),
        (commission >= 0, "COMMISSION не может быть отрицательной."),
        (fast_sma > 0 and slow_sma > 0, "FAST_SMA и SLOW_SMA должны быть больше нуля."),
        (fast_sma < slow_sma, "FAST_SMA должен быть меньше SLOW_SMA."),
        (rsi_period > 0, "RSI_PERIOD должен быть больше нуля."),
        (0 <= rsi_oversold <= 100 and 0 <= rsi_overbought <= 100, "RSI_OVERSOLD и RSI_OVERBOUGHT должны быть в диапазоне от 0 до 100."),
        (rsi_oversold < rsi_overbought, "RSI_OVERSOLD должен быть меньше RSI_OVERBOUGHT."),
    ]
    for condition, error_msg in checks:
        if not condition:
            raise ProjectError(error_msg)


def validate_optimizer_settings() -> None:
    candidate_groups = {
        "FAST_SMA_CANDIDATES": (FAST_SMA_CANDIDATES, lambda v: min(v) > 0),
        "SLOW_SMA_CANDIDATES": (SLOW_SMA_CANDIDATES, lambda v: min(v) > 0),
        "RSI_PERIOD_CANDIDATES": (RSI_PERIOD_CANDIDATES, lambda v: min(v) > 0),
        "RSI_OVERSOLD_CANDIDATES": (RSI_OVERSOLD_CANDIDATES, lambda v: 0 <= min(v)),
        "RSI_OVERBOUGHT_CANDIDATES": (RSI_OVERBOUGHT_CANDIDATES, lambda v: max(v) <= 100),
    }
    for name, (values, check) in candidate_groups.items():
        if not values or not check(values):
            raise ProjectError(f"{name} содержит недопустимые значения.")

    has_valid_combo = any(fast < slow for fast in FAST_SMA_CANDIDATES for slow in SLOW_SMA_CANDIDATES)
    if not has_valid_combo:
        raise ProjectError("В диапазонах оптимизатора нет ни одной комбинации, где fast SMA меньше slow SMA.")


def simple_moving_average(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period).mean().to_numpy()


def calculate_rsi(values: np.ndarray, period: int) -> np.ndarray:
    close_series = pd.Series(values, dtype="float64")
    delta = close_series.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    avg_gain = gains.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(avg_gain != 0, 0.0)
    rsi[(avg_gain == 0) & (avg_loss == 0)] = 50.0
    return rsi.to_numpy()


def crossed_level(values: np.ndarray, level: float, direction: str) -> bool:
    """Проверяет, пересекла ли линия уровень. direction: 'up' или 'down'."""
    if len(values) < 2:
        return False
    previous, current = values[-2], values[-1]
    if pd.isna(previous) or pd.isna(current):
        return False
    if direction == "up":
        return previous <= level < current
    return previous >= level > current


def required_minimum_bars() -> int:
    slow_sma = max(SLOW_SMA_CANDIDATES) if USE_OPTIMIZER else SLOW_SMA
    rsi_period = max(RSI_PERIOD_CANDIDATES) if USE_OPTIMIZER else RSI_PERIOD
    return max(slow_sma, rsi_period) + 2


def load_market_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ProjectError(f"Файл {display_path(path)} не найден. Сначала выполните make fetch.")

    try:
        df = pd.read_parquet(path)
    except Exception as exc:
        raise ProjectError(f"Не удалось прочитать файл {display_path(path)}: {exc}") from exc

    if "Date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.set_index("Date")
    elif not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as exc:
            raise ProjectError("Индекс свечей должен содержать дату и время.") from exc

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ProjectError(f"Недостаточно колонок: {', '.join(missing_columns)}.")

    market_data = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    market_data = market_data[~market_data.index.duplicated(keep="last")].sort_index()
    market_data[list(REQUIRED_COLUMNS)] = market_data[list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")

    if market_data.isna().any().any():
        raise ProjectError("Некорректные значения в данных.")

    minimum_bars = required_minimum_bars()
    if len(market_data) < minimum_bars:
        raise ProjectError(
            f"Для стратегии нужно минимум {minimum_bars} свечей, сейчас доступно только {len(market_data)}."
        )

    return market_data


class SmaRsiStrategy(Strategy):
    fast_sma = FAST_SMA
    slow_sma = SLOW_SMA
    rsi_period = RSI_PERIOD
    rsi_oversold = RSI_OVERSOLD
    rsi_overbought = RSI_OVERBOUGHT

    def init(self) -> None:
        self.fast_ma = self.I(simple_moving_average, self.data.Close, self.fast_sma, name=f"SMA {self.fast_sma}")
        self.slow_ma = self.I(simple_moving_average, self.data.Close, self.slow_sma, name=f"SMA {self.slow_sma}")
        self.rsi = self.I(calculate_rsi, self.data.Close, self.rsi_period, name=f"RSI {self.rsi_period}", overlay=False)

    def next(self) -> None:
        long_signal = crossover(self.fast_ma, self.slow_ma) and crossed_level(self.rsi, self.rsi_oversold, "up")
        short_signal = crossover(self.slow_ma, self.fast_ma) and crossed_level(self.rsi, self.rsi_overbought, "down")

        if long_signal:
            if self.position:
                self.position.close()
            self.buy()
        elif short_signal:
            if self.position:
                self.position.close()
            self.sell()


def save_trade_report(stats: pd.Series, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    trades = stats.get("_trades")
    if trades is None:
        raise ProjectError("Backtesting.py не вернул таблицу сделок.")
    trades.to_csv(output_file, index=False)


def save_plot(backtest: Backtest, stats: pd.Series, output_file: Path) -> None:
    try:
        backtest.plot(results=stats, filename=str(output_file), open_browser=True)
    except Exception as exc:
        raise ProjectError(f"Не удалось сохранить график {display_path(output_file)}: {exc}") from exc


def optimization_score(stats: pd.Series) -> float:
    trades = stats.get("# Trades", 0)
    result = stats.get("Return [%]", float("-inf"))
    if pd.isna(trades) or trades <= 0:
        return -1_000_000.0
    if pd.isna(result):
        result = float("-inf")
    return float(trades) * 1000 + float(result)


def build_backtest(market_data: pd.DataFrame) -> Backtest:
    return Backtest(
        market_data,
        SmaRsiStrategy,
        cash=INITIAL_CASH,
        commission=COMMISSION,
        margin=1 / LEVERAGE,
        hedging=False,
        trade_on_close=False,
        finalize_trades=True,
    )


def optimize_strategy(backtest: Backtest) -> pd.Series:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Searching for best of .* configurations.", category=UserWarning)
        warnings.filterwarnings(
            "ignore",
            message="If you want to use multi-process optimization.*",
            category=RuntimeWarning,
        )
        return backtest.optimize(
            fast_sma=FAST_SMA_CANDIDATES,
            slow_sma=SLOW_SMA_CANDIDATES,
            rsi_period=RSI_PERIOD_CANDIDATES,
            rsi_oversold=RSI_OVERSOLD_CANDIDATES,
            rsi_overbought=RSI_OVERBOUGHT_CANDIDATES,
            maximize=optimization_score,
            constraint=lambda p: p.fast_sma < p.slow_sma and p.rsi_oversold < p.rsi_overbought,
        )


def print_summary(stats: pd.Series, market_data: pd.DataFrame) -> None:
    summary_keys = [
        "Return [%]",
        "Buy & Hold Return [%]",
        "# Trades",
        "Win Rate [%]",
        "Max. Drawdown [%]",
        "Equity Final [$]",
        "Sharpe Ratio",
    ]

    strategy = stats.get("_strategy")
    fast_sma = getattr(strategy, "fast_sma", FAST_SMA)
    slow_sma = getattr(strategy, "slow_sma", SLOW_SMA)
    rsi_period = getattr(strategy, "rsi_period", RSI_PERIOD)
    rsi_oversold = getattr(strategy, "rsi_oversold", RSI_OVERSOLD)
    rsi_overbought = getattr(strategy, "rsi_overbought", RSI_OVERBOUGHT)

    print("Бэктест завершён.")
    print(f"Источник данных: {display_path(MARKET_DATA_FILE)}")
    print(f"Диапазон свечей: {market_data.index[0]} -> {market_data.index[-1]}")
    print(f"Депозит: {INITIAL_CASH}")
    print(f"Плечо: {LEVERAGE}x")
    print(f"Комиссия: {COMMISSION}")
    print(f"Стратегия: SMA({fast_sma}/{slow_sma}) + RSI({rsi_period})")
    print(f"RSI уровни: oversold={rsi_oversold}, overbought={rsi_overbought}")
    print(f"Оптимизатор: {'включен' if USE_OPTIMIZER else 'выключен'}")
    print(f"Сделки: {display_path(TRADES_FILE)}")
    if GENERATE_PLOT:
        print(f"График: {display_path(PLOT_FILE)}")

    print("\nКлючевая статистика:")
    for key in summary_keys:
        value = stats.get(key)
        print(f"- {key}: {value}")


def main() -> None:
    validate_strategy_settings(
        initial_cash=INITIAL_CASH,
        leverage=LEVERAGE,
        commission=COMMISSION,
        fast_sma=FAST_SMA,
        slow_sma=SLOW_SMA,
        rsi_period=RSI_PERIOD,
        rsi_oversold=RSI_OVERSOLD,
        rsi_overbought=RSI_OVERBOUGHT,
    )
    if USE_OPTIMIZER:
        validate_optimizer_settings()

    market_data = load_market_data(MARKET_DATA_FILE)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    backtest = build_backtest(market_data)
    if USE_OPTIMIZER:
        print("Запуск оптимизатора стратегии...")
        stats = optimize_strategy(backtest)
    else:
        stats = backtest.run()

    save_trade_report(stats, TRADES_FILE)
    if GENERATE_PLOT:
        save_plot(backtest, stats, PLOT_FILE)

    print_summary(stats, market_data)


if __name__ == "__main__":
    try:
        main()
    except ProjectError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1)
