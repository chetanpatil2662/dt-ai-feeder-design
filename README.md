# Digital Twin–Driven AI Optimisation of Electrical Feeder Design

Code of the Master's thesis *"Digital Twin–Driven AI Optimization of Electrical Feeder Design for
Oil & Gas EPC Projects"* (FOM University of Applied Sciences).

The framework sizes the low-voltage (415 V) feeder cables of an industrial plant with a
**design-time Digital Twin** and an **AI recommender**:

- **Digital Twin** (`dt/`): a physics-based model of the feeders and of the 415 V network.
  It checks ampacity after derating, running and starting voltage drop and short-circuit
  withstand of every cable option, and verifies the network with a pandapower load flow and an
  IEC 60909 short-circuit calculation.
- **AI** (`dt/ai.py`): a random forest (gradient boosting for comparison) trained on synthetic
  scenarios that the Digital Twin labels with the cheapest feasible cable.
- **Propose and verify**: the AI proposes the `k` most likely cables, the Digital Twin checks each
  of them, and an exhaustive search is the fallback. No unchecked proposal reaches the engineer.
- **Decision support** (`app/`): a Streamlit interface with feeder checks, network results and
  what-if analysis.

## Repository structure

```
dt/                 Digital Twin and AI package (see dt/README.md)
  config.py         assumptions not contained in the case data
  data.py           loads the anonymised CSV files
  sizing.py         sizing engine and exhaustive search
  network.py        pandapower network: load flow, IEC 60909 short circuit
  twin.py           full twin run with the network verification loop
  scenarios.py      synthetic scenarios and labels
  ai.py             recommender, top-k proposals verified by the twin
app/streamlit_app.py  decision-support interface
scripts/            validation, training, figures, tables and study sheets of the thesis
tests/              unit tests of the sizing engine
data/               case data (not published, see data/README.md)
demo_data/          synthetic demo plant for the public app (fictional, see scripts/make_demo_data.py)
results/, models/   outputs written by the scripts (not versioned)
```

## Demo without the case data

Without the confidential files, the app starts with a **synthetic demo plant** of 42 fictional feeders
and trains a small AI model at the first start. The numbers of the demo therefore differ from the
results of the thesis. The scripts of the thesis never use the demo data.

## Setup

Python 3.12 is used.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt          # runtime
.venv/bin/pip install -r requirements-dev.txt      # tests, linting, screenshot scripts
```

## Usage

Place the three CSV files described in `data/README.md` in `data/`, then:

```bash
.venv/bin/python -m pytest                          # unit tests
.venv/bin/python scripts/validate_dt.py             # Digital Twin vs conventional design -> results/
.venv/bin/python scripts/train_ai.py                # scenarios, cross-validation, model (about 4 min)
.venv/bin/streamlit run app/streamlit_app.py        # decision-support interface
```

Scripts that produce the figures and tables of the thesis (they write to `thesis/`):

| Script | Output |
|---|---|
| `scripts/make_figures.py` | result charts and `results/thesis_numbers.json` |
| `scripts/make_appendix.py` | appendix tables (LaTeX) |
| `scripts/make_pp_studies.py` | pandapower studies: load-flow scenarios, short circuit, motor starting |
| `scripts/make_pp_thesis_figs.py` | network-study figures and tables of Chapter 5 |
| `scripts/make_sld_sheets.py` | A3 load-flow and short-circuit single-line diagram sheets |
| `scripts/grid_tables.py` | adds grid lines to the generated tables (called by the scripts above) |
| `scripts/screenshot_*.py` | screenshots of the code and of the running app (needs Playwright) |

## Assumptions and limitations

Transformer ratings and impedances, the source fault level, clearing times and the cost index
are not contained in the case data and are assumed in `dt/config.py`. Results describe a model
of the network, not measured conditions, and are based on one plant.

## Code quality

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```
