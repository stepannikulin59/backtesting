PYTHON = .venv/bin/python
PIP = .venv/bin/pip

.PHONY: venv install fetch backtest demo clean

venv:
	python3 -m venv .venv

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

fetch:
	$(PYTHON) klines_extended.py

backtest:
	$(PYTHON) backtest.py

demo: fetch backtest

clean:
	rm -rf data reports
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
