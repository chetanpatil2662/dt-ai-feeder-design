"""Validate the Digital Twin against the case data of the industrial plant (thesis section 5.1).

Run:  .venv/bin/python scripts/validate_dt.py
Writes results/*.csv and results/validation_summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders  # noqa: E402
from dt.twin import run_twin  # noqa: E402

OUT = ROOT / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    feeders = load_feeders()
    a = Assumptions()
    res = run_twin(a, diversity=0.8)
    s = res.sized

    # 1) reproduction of the spreadsheet (running VD with the engineer's cable)
    ref = feeders.set_index("cable_id")["vd_run_corrected_pct"]
    err = (s.set_index("cable_id")["design_vd_run_pct"] - ref).abs()

    # 2) DT check of the conventional design
    fails = s["design_fails"].value_counts()

    # 3) sensitivity: fault current from the DT instead of the flat 65 kA
    res_ik = run_twin(Assumptions(sc_current_source="dt"), diversity=0.8)

    s.to_csv(OUT / "dt_feeder_results.csv", index=False)
    res.lf_design.to_csv(OUT / "network_loadflow_design.csv", index=False)
    res.lf_dt.to_csv(OUT / "network_loadflow_dt.csv", index=False)
    res.sc_bus.to_csv(OUT / "network_short_circuit.csv", index=False)
    pd.DataFrame(res.history).to_csv(OUT / "verification_loop_history.csv", index=False)

    boards = {k: round(v, 1) for k, v in res.ik_board.items() if k in set(feeders["from_tag"])}
    lines = [
        "# Digital Twin validation -- industrial plant, 415 V AC feeders",
        "",
        f"Feeders: {len(s)} | runtime of one full twin run: {res.runtime_s:.1f} s | "
        f"cable options evaluated: {res.history[-1]['evaluations']}",
        "",
        "## 1. Reproduction of the spreadsheet (running voltage drop, engineer's cable)",
        f"- max absolute deviation: {err.max():.4f} percentage points",
        f"- mean absolute deviation: {err.mean():.5f} percentage points",
        "",
        "## 2. DT check of the conventional design (corrected currents)",
        *[f"- {k}: {v}" for k, v in fails.items()],
        f"- cumulative VD failures in the network (design): {int((~s['design_ok_vd_total'].astype(bool)).sum())}",
        "",
        "## 3. Exhaustive DT search vs conventional design",
        *[f"- {k}: {v}" for k, v in s["change"].value_counts().items()],
        f"- indicative capex: design {s['design_capex_eur'].sum():,.0f} EUR, DT {s['dt_capex_eur'].sum():,.0f} EUR",
        f"- losses at full load: design {s['design_loss_kW'].sum():.1f} kW, DT {s['dt_loss_kW'].sum():.1f} kW",
        "",
        "## 4. Verification loop (network level)",
        *[
            f"- iteration {h['iteration']}: {h['network_vd_failures']} cumulative-VD failures, "
            f"capex {h['dt_capex_eur']:,.0f} EUR"
            for h in res.history
        ],
        f"- feeders changed by the loop: {int(s['repaired_in_loop'].sum())}",
        "",
        "## 5. Short-circuit levels from the DT (IEC 60909, assumed transformer data)",
        *[f"- {k}: {v} kA" for k, v in sorted(boards.items())],
        "",
        f"With DT fault currents instead of a flat 65 kA: capex {res_ik.sized['dt_capex_eur'].sum():,.0f} EUR, "
        f"changes {res_ik.sized['change'].value_counts().to_dict()}",
        "",
        "Assumptions: see dt/config.py (cost model is an indicative index, not vendor prices).",
    ]
    (OUT / "validation_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
