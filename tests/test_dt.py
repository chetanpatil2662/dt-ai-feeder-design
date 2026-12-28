import math
from pathlib import Path

import pandas as pd
import pytest

from dt.config import Assumptions
from dt.data import load_feeders, load_library
from dt.sizing import design_option, evaluate, search_feeder, to_input, vd_pct

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def data():
    if not (DATA_DIR / "plant_x_feeders.csv").exists():
        pytest.skip("confidential case data not included (see data/README.md)")
    return load_feeders(), load_library(), Assumptions()


def test_vd_formula_matches_hand_calculation():
    # 100 A, 1 run, 200 m, 0.200 + j0.080 ohm/km, pf 0.8:
    # sqrt(3) * 100 * 0.2 * (0.200 * 0.8 + 0.080 * 0.6) / 400 * 100 = 1.801 %
    assert vd_pct(100, 1, 200, 0.200, 0.080, 0.8, 400) == pytest.approx(1.801, abs=0.001)


def test_demo_plant_runs_and_verified_design_passes(monkeypatch):
    import dt.data as d
    from dt.twin import run_twin

    monkeypatch.setattr(d, "DATA_DIR", d.DEMO_DIR)
    s = run_twin().sized
    assert len(s) == 42
    assert s["dt_size"].notna().all()
    assert s["dt_ok_vd_total"].astype(bool).all()


def test_short_circuit_area_matches_typical_calc(data):
    feeders, lib, a = data
    f = to_input(feeders[feeders.cable_id == "C-001"].iloc[0], a)
    ev = evaluate(f, design_option(f, lib), f.design_runs, a)
    assert f.protection == "ACB_MOTOR"
    assert ev["A_sc_req_mm2"] == pytest.approx(65 * 1000 * math.sqrt(0.25) / 94, rel=1e-6)  # 345.7 mm2
    assert ev["feasible"]


def test_design_vd_reproduced_for_all_feeders(data):
    feeders, lib, a = data
    for _, row in feeders.iterrows():
        f = to_input(row, a)
        ev = evaluate(f, design_option(f, lib), f.design_runs, a)
        assert ev["vd_run_pct"] == pytest.approx(row["vd_run_corrected_pct"], abs=0.01), row["cable_id"]


def test_search_returns_cheapest_feasible(data):
    feeders, lib, a = data
    f = to_input(feeders[feeders.cable_id == "C-037"].iloc[0], a)
    best, n, rows = search_feeder(f, lib, a)
    feas = [r for r in rows if r["feasible"]]
    assert best["feasible"] and n == len(rows)
    assert best["capex_eur"] == min(r["capex_eur"] for r in feas)


def test_ampacity_check_uses_derating(data):
    feeders, lib, a = data
    f = to_input(feeders.iloc[0], a)
    opt = pd.Series(
        {
            "area_mm2": 25.0,
            "conductor": "AL",
            "R_ohm_per_km_90C": 1.54,
            "X_ohm_per_km": 0.08,
            "ampacity_ground_A": 95.0,
            "ampacity_air_A": 93.0,
        }
    )
    ev = evaluate(f, opt, 1, a)
    assert ev["Iz_total_A"] == pytest.approx(95.0 * f.derating)
    assert not ev["ok_ampacity"]


def test_ai_assisted_result_is_always_feasible(data):
    from dt.ai import Recommender, ai_assisted
    from dt.scenarios import features, generate, input_from_row

    feeders, lib, a = data
    scen = generate(feeders.head(30), lib, a, n_per_feeder=15, seed=1)
    rec = Recommender.fit(scen, "rf")
    test = generate(feeders.iloc[30:40], lib, a, n_per_feeder=5, seed=2, include_base=False)
    for _, r in test[test["label"] != "none"].iterrows():
        base = to_input(feeders[feeders.cable_id == r["cable_id"]].iloc[0], a)
        f = input_from_row(base, r)
        out = ai_assisted(rec, features(f), f, lib, a, k=1)
        assert out["best"]["feasible"]  # DT verification / fallback guarantees a safe cable
