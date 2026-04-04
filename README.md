# Backtesting Pet Project

Учебный проект для двух простых действий:

- получить свечи с Bybit;
- прогнать бэктест по стратегии `SMA crossover + RSI`.

Проект специально упрощён:

- запуск только через `make`;
- параметры меняются только в коде;
- основной скрипт выгрузки: `klines_extended.py`;
- основной скрипт бэктеста: `backtest.py`.

## Требования

- Python 3.10+
- `make`
- доступ в интернет для загрузки свечей с Bybit

## Установка

```bash
make venv
make install
```

## Как пользоваться

### 1. Выгрузить свечи

```bash
make fetch
```

Скрипт сохранит свечи в файл `data/latest_klines.parquet`.

### 2. Запустить бэктест

```bash
make backtest
```

`backtest.py` автоматически читает `data/latest_klines.parquet`.

Если файл ещё не создан, скрипт завершится с понятной ошибкой и попросит сначала выполнить `make fetch`.

### 3. Полный сценарий

```bash
make demo
```

Команда последовательно:

- загружает свечи;
- запускает бэктест.

## Где менять параметры

### Параметры выгрузки свечей

Открыть файл `klines_extended.py` и изменить блок `USER SETTINGS`:

- `SYMBOL`
- `INTERVAL`
- `TOTAL_CANDLES`
- `CATEGORY`

### Параметры бэктеста

Открыть файл `backtest.py` и изменить блок `USER SETTINGS`:

- `INITIAL_CASH` — стартовый депозит
- `LEVERAGE` — маржинальное плечо
- `COMMISSION` — комиссия
- `FAST_SMA`
- `SLOW_SMA`
- `RSI_PERIOD`
- `RSI_OVERSOLD`
- `RSI_OVERBOUGHT`
- `GENERATE_PLOT`
- `USE_OPTIMIZER`
- `FAST_SMA_CANDIDATES`
- `SLOW_SMA_CANDIDATES`
- `RSI_PERIOD_CANDIDATES`
- `RSI_OVERSOLD_CANDIDATES`
- `RSI_OVERBOUGHT_CANDIDATES`

## Логика стратегии

- long: быстрая SMA пересекает медленную вверх и RSI выходит выше уровня `RSI_OVERSOLD`;
- short: быстрая SMA пересекает медленную вниз и RSI опускается ниже уровня `RSI_OVERBOUGHT`;
- при противоположном сигнале текущая позиция закрывается;
- плечо передаётся в `backtesting.py` через `margin = 1 / LEVERAGE`.
- по умолчанию уже стоят параметры, найденные через встроенный оптимизатор `backtesting.py`, чтобы стратегия давала сделки на текущих данных.
- если установить `USE_OPTIMIZER = True`, `make backtest` сначала подберёт лучшие параметры из диапазонов в коде, а потом построит отчёт по лучшей найденной комбинации.

## Выходные файлы

После `make backtest` формируются:

- `reports/trades.csv`
- `reports/plot.html` при `GENERATE_PLOT = True`, после чего отчёт автоматически открывается в браузере

## Полезные команды

```bash
make test
make clean
```

## Ограничения проекта

- это учебный локальный проект;
- источник данных только Bybit;
- проект не предназначен для live-trading;
- параметры не передаются через CLI, а меняются вручную в коде.
