# Проект Backtesting

Учебный проект для локального бэктеста стратегии `SMA crossover + RSI` на свечах Bybit.

## Что делает проект

- загружает исторические свечи через Bybit API;
- сохраняет их в `data/latest_klines.parquet`;
- запускает бэктест на `backtesting.py`;
- сохраняет сделки в `reports/trades.csv`;
- строит HTML-график в `reports/plot.html`.

## Требования

- Python 3.10+
- `make`
- доступ в интернет для загрузки данных с Bybit

## Установка

```bash
make venv
make install
```

## Команды

```bash
make fetch      # загрузить свечи
make backtest   # запустить бэктест по последним данным
make demo       # загрузить свечи и сразу выполнить бэктест
make clean      # удалить сгенерированные данные и отчёты
```

## Где менять настройки

В `klines_extended.py`:

- `SYMBOL` — торговая пара, например `BTCUSDT`;
- `INTERVAL` — таймфрейм свечей;
- `TOTAL_CANDLES` — количество свечей для загрузки;
- `CATEGORY` — тип рынка: `linear`, `inverse` или `spot`.

В `backtest.py`:

- `INITIAL_CASH`, `LEVERAGE`, `COMMISSION` — параметры портфеля;
- `FAST_SMA`, `SLOW_SMA`, `RSI_PERIOD` — параметры индикаторов;
- `RSI_OVERSOLD`, `RSI_OVERBOUGHT` — уровни RSI;
- `GENERATE_PLOT` — строить ли HTML-график;
- `USE_OPTIMIZER` — запускать ли подбор параметров;
- `*_CANDIDATES` — диапазоны для оптимизатора.

## Логика стратегии

- `BUY`: быстрая SMA пересекает медленную вверх, а RSI выходит выше `RSI_OVERSOLD`.
- `SELL`: быстрая SMA пересекает медленную вниз, а RSI опускается ниже `RSI_OVERBOUGHT`.
- При противоположном сигнале открытая позиция закрывается и открывается новая в обратную сторону.

## Структура проекта

- `backtest.py` — запуск бэктеста и формирование отчётов.
- `klines_extended.py` — загрузка и нормализация свечей Bybit.
- `Makefile` — команды запуска.
