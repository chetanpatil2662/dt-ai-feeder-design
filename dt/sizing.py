"""Physics-based cable sizing engine of the design-time Digital Twin.

For one feeder and one cable option (conductor, size, parallel runs) it
checks the four sizing criteria used in the plant calculation and in
IEC 60364-5-52 / IEC 60364-4-43:

1. Ampacity            I_FLC / DF <= n * I_z
2. Running VD          sqrt(3) * I/n * L * (R cos phi + X sin phi) / V * 100 <= limit
3. Starting VD (DOL)   same formula with I_start and cos phi_start
4. Short-circuit       n * A >= I_k * sqrt(t) / k    (ACB-fed feeders only)

and returns losses and an indicative cost. ``search_feeder`` evaluates every
option of the library ("exhaustive Digital Twin search") and returns the
cheapest feasible one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pandas as pd

from .config import Assumptions

SQRT3 = math.sqrt(3.0)
SOURCE_BOARDS = {"PMCC-1", "EPMCC-1", "PMCC-3"}


@dataclass
class FeederInput:
    cable_id: str
    from_tag: str
    to_tag: str
    category: str
    feeder_type: str          # DOL, VFD, POWER
    P_kW: float
    I_run: float              # corrected full-load current [A]
    I_start: float            # corrected starting current [A] (0 = no start check)
    pf: float
    pf_start: float
    L_m: float                # length incl. margin [m]
    derating: float
    installation: str         # AIR / GROUND
    cores: float
    vd_limit: float
    vd_start_limit: float
    protection: str           # ACB_MOTOR, ACB_POWER, MCCB
    t_clear: float            # [s], only for ACB
    design_area: float
    design_runs: int
    design_conductor: str


def protection_of(row: pd.Series, a: Assumptions) -> tuple[str, float]:
    """Protective device rule derived from the two typical calculations of the case data."""
    if row["from_tag"] in SOURCE_BOARDS:
        if row["feeder_type"] == "DOL" and row["P_kW"] >= a.acb_motor_min_kW:
            return "ACB_MOTOR", a.t_clear_acb_motor_s
        if row["feeder_type"] == "POWER" and row["FLC_corrected_A"] >= a.acb_power_min_A:
            return "ACB_POWER", a.t_clear_acb_power_s
    return "MCCB", 0.0


def to_input(row: pd.Series, a: Assumptions) -> FeederInput:
    ratio = row["Ist_sheet_A"] / row["FLC_sheet_A"] if row["FLC_sheet_A"] else 0.0
    i_start = ratio * row["FLC_corrected_A"] if row["vd_start_limit_pct"] > 0 else 0.0
    prot, t = protection_of(row, a)
    return FeederInput(
        cable_id=row["cable_id"], from_tag=row["from_tag"], to_tag=row["to_tag"],
        category=str(row["to_category"]), feeder_type=row["feeder_type"], P_kW=float(row["P_kW"]),
        I_run=float(row["FLC_corrected_A"]), I_start=float(i_start),
        pf=float(row["pf"]), pf_start=float(row["pf_start"] or 0.3),
        L_m=float(row["length_with_margin_m"]), derating=float(row["derating_factor"]),
        installation=str(row["installation"]), cores=float(row["cores"]),
        vd_limit=float(row["vd_run_limit_pct"]), vd_start_limit=float(row["vd_start_limit_pct"]),
        protection=prot, t_clear=t,
        design_area=float(row["size_mm2"]), design_runs=int(row["runs"]),
        design_conductor=str(row["conductor"]),
    )


def vd_pct(i: float, runs: int, L_m: float, r: float, x: float, pf: float, v: float) -> float:
    sin = math.sqrt(max(0.0, 1 - pf * pf))
    return SQRT3 * (i / runs) * (L_m / 1000) * (r * pf + x * sin) / v * 100


def evaluate(f: FeederInput, opt: pd.Series, runs: int, a: Assumptions, ik_kA: float | None = None) -> dict:
    """Run all sizing checks for one cable option. This is one 'DT simulation'."""
    area, cond = float(opt["area_mm2"]), opt["conductor"]
    r, x = float(opt["R_ohm_per_km_90C"]), float(opt["X_ohm_per_km"])
    iz = float(opt["ampacity_ground_A"] if f.installation == "GROUND" else opt["ampacity_air_A"])
    v = a.v_nominal_V

    iz_total = runs * iz * f.derating
    vd_run = vd_pct(f.I_run, runs, f.L_m, r, x, f.pf, v)
    vd_start = vd_pct(f.I_start, runs, f.L_m, r, x, f.pf_start, v) if f.I_start > 0 else 0.0

    ik = a.ik_switchboard_kA if ik_kA is None else ik_kA
    if f.protection.startswith("ACB"):
        k = a.k_al_xlpe if cond == "AL" else a.k_cu_xlpe
        a_sc_req = ik * 1000 * math.sqrt(f.t_clear) / k
    else:
        a_sc_req = 0.0

    ok_amp = f.I_run <= iz_total + 1e-9
    ok_vd = vd_run <= f.vd_limit + 1e-9
    ok_start = f.I_start == 0 or vd_start <= f.vd_start_limit + 1e-9
    ok_sc = runs * area >= a_sc_req - 1e-9

    loss_kW = 3 * f.I_run ** 2 * (r / runs) * (f.L_m / 1000) / 1000
    c_mat = a.cu_cost_eur_per_mm2_m if cond == "CU" else a.al_cost_eur_per_mm2_m
    c_inst = a.install_cost_ground_eur_m if f.installation == "GROUND" else a.install_cost_air_eur_m
    capex = runs * f.L_m * (a.cable_cost_fixed_eur_m + c_mat * area * f.cores + c_inst)
    loss_cost_pv = loss_kW * 8760 * a.loss_factor * a.energy_price_eur_kwh * a.pv_factor
    return {
        "conductor": cond, "area_mm2": area, "runs": runs, "size": f"{runs}x{f.cores:g}Cx{area:g} {cond}",
        "Iz_total_A": iz_total, "util_pct": 100 * f.I_run / iz_total if iz_total else float("inf"),
        "vd_run_pct": vd_run, "vd_start_pct": vd_start, "A_sc_req_mm2": a_sc_req,
        "ok_ampacity": ok_amp, "ok_vd_run": ok_vd, "ok_vd_start": ok_start, "ok_sc": ok_sc,
        "feasible": ok_amp and ok_vd and ok_start and ok_sc,
        "loss_kW": loss_kW, "capex_eur": capex, "toc_eur": capex + loss_cost_pv,
        "R_ohm_km": r, "X_ohm_km": x, "Iz_A": iz,
    }


def governing(ev: dict) -> str:
    """Name the criteria that fail (or 'ok')."""
    names = [("ampacity", ev["ok_ampacity"]), ("running VD", ev["ok_vd_run"]),
             ("starting VD", ev["ok_vd_start"]), ("short circuit", ev["ok_sc"])]
    failed = [n for n, ok in names if not ok]
    return ", ".join(failed) if failed else "ok"


def candidates(f: FeederInput, lib: pd.DataFrame, a: Assumptions) -> pd.DataFrame:
    if a.conductor_policy == "as_designed":
        return lib[lib["conductor"] == f.design_conductor]
    if a.conductor_policy == "cu_up_to_16":
        return lib[((lib["conductor"] == "CU") & (lib["area_mm2"] <= 16)) |
                   ((lib["conductor"] == "AL") & (lib["area_mm2"] >= 25))]
    return lib


def design_option(f: FeederInput, lib: pd.DataFrame) -> pd.Series | None:
    m = lib[(lib["conductor"] == f.design_conductor) & (lib["area_mm2"] == f.design_area)]
    return None if m.empty else m.iloc[0]


def search_feeder(f: FeederInput, lib: pd.DataFrame, a: Assumptions, ik_kA: float | None = None):
    """Exhaustive DT search. Returns (best option dict or None, number of evaluations, all rows)."""
    rows = []
    for _, opt in candidates(f, lib, a).iterrows():
        max_r = a.max_runs if opt["area_mm2"] >= a.min_area_for_parallel_mm2 else 1
        for n in range(1, max_r + 1):
            rows.append(evaluate(f, opt, n, a, ik_kA))
    feas = [r for r in rows if r["feasible"]]
    key = "toc_eur" if a.objective == "toc" else "capex_eur"
    best = min(feas, key=lambda r: (r[key], r["runs"])) if feas else None
    return best, len(rows), rows


def size_all(feeders: pd.DataFrame, lib: pd.DataFrame, a: Assumptions,
             ik_by_board: dict[str, float] | None = None,
             vd_override: dict[str, float] | None = None) -> pd.DataFrame:
    """Check the conventional design and run the exhaustive search for every feeder.

    vd_override: tighter running-VD limit per cable_id (set by the network verification loop).
    """
    out = []
    vd_override = vd_override or {}
    for _, row in feeders.iterrows():
        f = to_input(row, a)
        ik = None
        if a.sc_current_source == "dt" and ik_by_board:
            ik = ik_by_board.get(f.from_tag)
        d_opt = design_option(f, lib)
        d = evaluate(f, d_opt, f.design_runs, a, ik) if d_opt is not None else None
        if f.cable_id in vd_override:  # search with the tightened limit, report the design as is
            f = replace(f, vd_limit=min(f.vd_limit, vd_override[f.cable_id]))
        best, n_eval, _ = search_feeder(f, lib, a, ik)
        rec = {
            "cable_id": f.cable_id, "from_tag": f.from_tag, "to_tag": f.to_tag, "category": f.category,
            "feeder_type": f.feeder_type, "P_kW": f.P_kW, "I_run_A": f.I_run, "I_start_A": f.I_start,
            "L_m": f.L_m, "installation": f.installation, "derating": f.derating,
            "protection": f.protection, "t_clear_s": f.t_clear,
            "vd_limit_pct": f.vd_limit, "vd_start_limit_pct": f.vd_start_limit, "n_evaluations": n_eval,
        }
        if d:
            rec.update({
                "design_size": d["size"], "design_area_total": d["area_mm2"] * d["runs"],
                "design_vd_run_pct": d["vd_run_pct"], "design_vd_start_pct": d["vd_start_pct"],
                "design_util_pct": d["util_pct"], "design_A_sc_req": d["A_sc_req_mm2"],
                "design_feasible": d["feasible"], "design_fails": governing(d),
                "design_capex_eur": d["capex_eur"], "design_toc_eur": d["toc_eur"], "design_loss_kW": d["loss_kW"],
            })
        if best:
            rec.update({
                "dt_size": best["size"], "dt_conductor": best["conductor"], "dt_area_mm2": best["area_mm2"],
                "dt_runs": best["runs"], "dt_area_total": best["area_mm2"] * best["runs"],
                "dt_vd_run_pct": best["vd_run_pct"], "dt_vd_start_pct": best["vd_start_pct"],
                "dt_util_pct": best["util_pct"], "dt_capex_eur": best["capex_eur"],
                "dt_toc_eur": best["toc_eur"], "dt_loss_kW": best["loss_kW"],
                "dt_governing": _binding(f, best, lib, a, ik),
            })
        out.append(rec)
    df = pd.DataFrame(out)
    if "dt_area_total" in df and "design_area_total" in df:
        df["change"] = [
            "no solution" if pd.isna(dt) else
            "same" if s == ds else ("smaller" if dt < da else "larger" if dt > da else "different")
            for dt, da, s, ds in zip(df["dt_area_total"], df["design_area_total"],
                                     df.get("dt_size"), df.get("design_size"), strict=False)
        ]
    return df


def _binding(f: FeederInput, best: dict, lib: pd.DataFrame, a: Assumptions, ik) -> str:
    """Which criterion stops the next smaller size (same runs) from being feasible."""
    smaller = lib[(lib["conductor"] == best["conductor"]) & (lib["area_mm2"] < best["area_mm2"])]
    if smaller.empty:
        return "smallest size"
    ev = evaluate(f, smaller.iloc[-1], best["runs"], a, ik)
    return governing(ev) if not ev["feasible"] else "cost (runs/conductor)"
