PYTHON ?= python

.PHONY: setup test evaluate dashboard figures

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

evaluate:
	$(PYTHON) evaluation/evaluate.py --grid all --workload cyclic --model-path rl/models/final_model.zip

dashboard:
	$(PYTHON) -m streamlit run visualization/dashboard.py

figures:
	$(PYTHON) scripts/make_figures.py
