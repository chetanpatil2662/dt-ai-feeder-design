"""Design-time Digital Twin: sizing engine + network model + verification loop.

    1. size every feeder on its own (exhaustive search, like an engineer would per feeder)
    2. put the selected cables into the pandapower network model
    3. load flow + IEC 60909 short circuit on the whole network
    4. verification loop: where the cumulative voltage drop is too high, tighten
       that feeder's own voltage-drop budget and search again, until the whole
       network passes (or max_iter is reached)
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import pandas as pd

from .config import Assumptions
from .data import load_feeders, load_library, load_loads
from .network import (build_network, cable_choice_from, ik_by_board, run_load_flow,
                      run_short_circuit, standby_from_load_list)
from .sizing import size_all

warnings.filterwarnings("ignore", module="pandapower")


@dataclass
class TwinResult:
    sized: pd.DataFrame            # per feeder: conventional design check + DT selection
    lf_design: pd.DataFrame        # network load flow with the conventional design
    lf_dt: pd.DataFrame            # network load flow with the verified DT selection
    sc_bus: pd.DataFrame           # IEC 60909 I_k'' per bus (conventional design)
    ik_board: dict
    history: list = field(default_factory=list)
    runtime_s: float = 0.0


def run_twin(a: Assumptions | None = None, diversity: float = 0.8, repair: bool = True,
             max_iter: int = 6, feeders: pd.DataFrame | None = None) -> TwinResult:
    t0 = time.perf_counter()
    a = a or Assumptions()
    f = load_feeders() if feeders is None else feeders
    lib = load_library()
    standby = standby_from_load_list(load_loads())

    # conventional design in the network: load flow and short-circuit levels
    sized = size_all(f, lib, a)
    net_d = build_network(f, cable_choice_from(sized, lib, "design"), a, diversity, standby)
    lf_design = run_load_flow(net_d, f, a)
    sc_bus = run_short_circuit(net_d)
    ik = ik_by_board(net_d)
    if a.sc_current_source == "dt":
        sized = size_all(f, lib, a, ik)

    override: dict[str, float] = {}
    history = []
    lf = lf_design
    for it in range(max_iter + 1):
        net = build_network(f, cable_choice_from(sized, lib, "dt"), a, diversity, standby)
        lf = run_load_flow(net, f, a)
        fails = lf[~lf["ok_vd_total"]]
        history.append({"iteration": it, "network_vd_failures": len(fails),
                        "dt_capex_eur": sized["dt_capex_eur"].sum(),
                        "evaluations": int(sized["n_evaluations"].sum())})
        if fails.empty or not repair or it == max_iter:
            break
        own = sized.set_index("cable_id")["dt_vd_run_pct"]
        for _, x in fails.iterrows():
            excess = x["vd_total_pct"] - x["vd_total_limit_pct"]
            override[x["cable_id"]] = min(override.get(x["cable_id"], 99.0), own[x["cable_id"]] - excess - 0.05)
        sized = size_all(f, lib, a, ik if a.sc_current_source == "dt" else None, override)

    sized = sized.merge(lf[["cable_id", "vd_total_pct", "vd_total_limit_pct", "ok_vd_total", "loading_pct", "path"]]
                        .rename(columns={"vd_total_pct": "dt_vd_total_pct", "ok_vd_total": "dt_ok_vd_total",
                                         "loading_pct": "dt_loading_pct"}),
                        on="cable_id", how="left")
    sized = sized.merge(lf_design[["cable_id", "vd_total_pct", "ok_vd_total"]]
                        .rename(columns={"vd_total_pct": "design_vd_total_pct", "ok_vd_total": "design_ok_vd_total"}),
                        on="cable_id", how="left")
    sized["repaired_in_loop"] = sized["cable_id"].isin(override)
    return TwinResult(sized, lf_design, lf, sc_bus, ik, history, time.perf_counter() - t0)
