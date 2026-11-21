# ScreenSmart: rules for this repo

Project: a two-stage system for US theatrical releases (Sunway University final year project). Stage One forecasts opening-weekend gross with an 80% range. Stage Two recommends a limited, standard or wide release with a probability. The plan is the proposal, Chapter 3. Code: src/screensmart/. Dashboard: app/streamlit_app.py. Tests: tests/test_core.py.

Data split: 2018 to 2022 train, 2023 validation, 2024 test.

## Rules
- Never use 2024 results to choose or tune anything. To judge a change, compare on the 2023 validation films only. 2024 is scored once, in the final run.
- Don't change the model lineup, the model-selection rule, the Optuna trial count (30), the 80% range or the tier cut-offs (600 and 2,500) unless I ask.
- Every fix gets a test in tests/. Run `make test` after each change. All tests must pass.
- Never print, log or commit API keys or anything in .env.
- Don't run `make real` or `make collect` unless I ask. They take a long time and overwrite results.
- Before anything overwrites artifacts/real/ or data/real/processed/, copy them to artifacts/real_backup_<date>/ and data/real/processed_backup_<date>/.
- Commit each finished change separately with a clear message. Don't push unless I ask.
- Text people see in the dashboard: plain English, short sentences, no jargon without a tooltip, no em dashes.
- When you finish a task, tell me what changed, in which files, and how you checked it.

## Commands
- make test: run the tests
- make demo: synthetic data end to end (about 10 minutes)
- make real: full real-data run plus the early-forecast models
- make app: dashboard at http://localhost:8501
- .venv/bin/python -m screensmart build --dataset real: rebuild the data tables only
- .venv/bin/python -m screensmart card --dataset real: rewrite the model card from saved results
- .venv/bin/python -m screensmart bundle --dataset real: rebuild the hosted-dashboard bundle
