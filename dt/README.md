# Design-time Digital Twin (code)

| File | What it does | Thesis section |
|---|---|---|
| `config.py` | All assumptions not in the case data (fault level, clearing times, cost index, transformer data) | 4.5 |
| `data.py` | Loads the anonymised CSVs in `data/` | 4.1–4.3 |
| `sizing.py` | Sizing engine: ampacity, running/starting VD, short-circuit withstand, losses, cost; exhaustive search | 4.5 |
| `network.py` | pandapower model of the 415 V network: load flow (cumulative VD), IEC 60909 short circuit | 4.5 |
| `twin.py` | Runs everything + verification loop ("DT verifies") | 4.8 |
| `scenarios.py` | Synthetic scenarios from the real feeders, labelled by the exhaustive DT search | 3.5, 4.6 |
| `ai.py` | Random Forest / gradient boosting recommender; AI proposes k options, DT verifies, fallback to full search | 4.7, 4.8 |

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
.venv/bin/python -m pytest -q tests                                       # tests
.venv/bin/python scripts/validate_dt.py                                   # results/ + validation_summary.md
.venv/bin/python scripts/train_ai.py                                      # AI: ~4 min -> results/ai_summary.md, models/
.venv/bin/streamlit run app/streamlit_app.py                              # app
```

Validation of the AI is grouped by feeder family (A/B pairs with identical
inputs are never split between training and test).
