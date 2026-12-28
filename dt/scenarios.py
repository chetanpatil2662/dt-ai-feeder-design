"""Synthetic design scenarios for training and testing the AI model (thesis 3.5 / 4.6).

Every real plant feeder is a 'seed'. A scenario changes the load, cable
length, power factor, installation, derating and future-load margin of one
seed. The exhaustive DT search labels each scenario with its cheapest
feasible cable, so the labels come from physics, not from the engineer.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import Assumptions
from .sizing import FeederInput, search_feeder, to_input

# derating factors used in the case data per installation
DERATING = {"GROUND": [0.3888, 0.54], "AIR": [0.623]}

RANGES = {
    # name: (load, length, pf_delta, margin_max, p_flip_installation)
    "train": (0.7, 1.3, 0.05, 0.25, 0.2),
    "stress": (0.5, 1.8, 0.10, 0.50, 0.5),   # robustness test (RQ3): wider than training
}


def perturb(f: FeederInput, rng: np.random.Generator, kind: str = "train") -> tuple[FeederInput, dict]:
    lo, hi, dpf, mmax, pflip = RANGES[kind]
    k_load = rng.uniform(lo, hi)
    k_len = rng.uniform(lo, hi)
    margin = rng.uniform(0, mmax)
    pf = float(np.clip(f.pf + rng.uniform(-dpf, dpf), 0.6, 0.98))
    inst, der = f.installation, f.derating
    if rng.random() < pflip:
        inst = "AIR" if inst == "GROUND" else "GROUND"
        der = float(rng.choice(DERATING[inst]))
    der = float(np.clip(der * rng.uniform(0.9, 1.1), 0.3, 1.0))
    k_i = k_load * (1 + margin) * f.pf / pf          # same kW at another pf -> other current
    g = replace(f, I_run=f.I_run * k_i, I_start=f.I_start * k_load * (1 + margin),
                L_m=f.L_m * k_len, pf=pf, installation=inst, derating=der)
    return g, {"k_load": k_load, "k_len": k_len, "margin": margin, "pf_new": pf}


def features(f: FeederInput) -> dict:
    """Model inputs: raw design inputs plus physics-informed ratios."""
    return {
        "I_run": f.I_run, "I_start": f.I_start, "L_m": f.L_m, "pf": f.pf, "pf_start": f.pf_start,
        "derating": f.derating, "ground": int(f.installation == "GROUND"),
        "dol": int(f.feeder_type == "DOL"), "vfd": int(f.feeder_type == "VFD"),
        "cores": f.cores, "cu": int(f.design_conductor == "CU"),
        "vd_limit": f.vd_limit, "vd_start_limit": f.vd_start_limit,
        "t_clear": f.t_clear, "acb": int(f.protection.startswith("ACB")),
        # physics-informed features
        "I_req": f.I_run / f.derating,                       # ampacity needed
        "IL_run": f.I_run * f.L_m / max(f.vd_limit, 0.1),     # ~ conductor area needed for VD
        "IL_start": (f.I_start * f.L_m / f.vd_start_limit) if f.vd_start_limit else 0.0,
    }


def label(best: dict | None) -> str:
    return "none" if best is None else f"{best['runs']}x{best['area_mm2']:g} {best['conductor']}"


def generate(feeders: pd.DataFrame, lib: pd.DataFrame, a: Assumptions, n_per_feeder: int = 100,
             kind: str = "train", seed: int = 7, include_base: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, row in feeders.iterrows():
        base = to_input(row, a)
        variants = [(base, {"k_load": 1.0, "k_len": 1.0, "margin": 0.0, "pf_new": base.pf})] if include_base else []
        variants += [perturb(base, rng, kind) for _ in range(n_per_feeder)]
        for i, (f, meta) in enumerate(variants):
            best, n_eval, _ = search_feeder(f, lib, a)
            rows.append({"cable_id": base.cable_id, "variant": i, "is_base": include_base and i == 0,
                         **meta, **features(f), "label": label(best), "n_eval_exhaustive": n_eval,
                         "opt_capex": best["capex_eur"] if best else np.nan})
    return pd.DataFrame(rows)


def input_from_row(base: FeederInput, r: pd.Series) -> FeederInput:
    """Rebuild the scenario's FeederInput from a scenario table row (for DT verification)."""
    return replace(base, I_run=r["I_run"], I_start=r["I_start"], L_m=r["L_m"], pf=r["pf"],
                   installation="GROUND" if r["ground"] else "AIR", derating=r["derating"])
