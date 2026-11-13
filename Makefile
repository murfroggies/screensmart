PY := .venv/bin/python
TRIALS ?= 30

setup:            ## create the venv and install everything
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt -e .
	./scripts/fix_lightgbm_macos.sh

demo:             ## synthetic demo data + full pipeline
	$(PY) -m screensmart demo-data
	$(PY) -m screensmart all --dataset demo --trials $(TRIALS)

collect:          ## pull pre-release signals for the real film list (needs data/real/raw/boxoffice*)
	$(PY) -m screensmart collect --dataset real

real:             ## full pipeline on real data
	$(PY) -m screensmart all --dataset real --trials $(TRIALS)
	$(PY) -m screensmart early --dataset real --trials $(TRIALS)

app:              ## dashboard on http://localhost:8501
	.venv/bin/streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest -q

.PHONY: setup demo collect real app test
