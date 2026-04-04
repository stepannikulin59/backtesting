PYTHON = .venv/bin/python
PIP = .venv/bin/pip

.PHONY: venv install fetch backtest demo test clean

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

test:
	$(PYTHON) -m unittest discover -s tests -v

clean:
	rm -rf data reports .pytest_cache
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
