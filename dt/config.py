"""Design assumptions of the Digital Twin.

Everything that is NOT in the plant data lives here, with its source or the
reason for the value. The Streamlit app lets the engineer change every value.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Assumptions:
    # --- system -------------------------------------------------------------
    v_nominal_V: float = 415.0                 # LV system voltage (case data)

    # --- short circuit (case data: "65 kA for 0.25 s" / "65 kA for 1 s") -------
    ik_switchboard_kA: float = 65.0            # design fault rating of 415 V boards
    t_clear_acb_motor_s: float = 0.25          # ACB-fed motor feeders (typical calc 1)
    t_clear_acb_power_s: float = 1.0           # ACB-fed power feeders (typical calc 2)
    k_al_xlpe: float = 94.0                    # A*s^0.5/mm2, IEC 60364-4-43 Table 43A (XLPE)
    k_cu_xlpe: float = 143.0
    acb_motor_min_kW: float = 55.0             # rule: DOL motors >= 55 kW on a PMCC are ACB fed
    acb_power_min_A: float = 200.0             # rule: power feeders >= 200 A on a PMCC are ACB fed
    sc_current_source: str = "rating"          # "rating" = 65 kA as in the sheet, "dt" = Ik'' from the DT

    # --- search space -----------------------------------------------------------
    max_runs: int = 6
    min_area_for_parallel_mm2: float = 95.0    # parallel runs only for big cables (site practice)
    conductor_policy: str = "as_designed"      # "as_designed" | "any" | "cu_up_to_16"

    # --- cumulative voltage drop (IEC 60364-5-52 Annex G, private LV supply) -----
    vd_total_limit_lighting_pct: float = 6.0
    vd_total_limit_other_pct: float = 8.0

    # --- indicative cost model (NOT vendor prices -- cost index for comparison) --
    cable_cost_fixed_eur_m: float = 4.0        # sheath, armour, handling per metre and run
    cu_cost_eur_per_mm2_m: float = 0.17        # per conductor mm2 per metre
    al_cost_eur_per_mm2_m: float = 0.04
    install_cost_ground_eur_m: float = 12.0    # per run and metre
    install_cost_air_eur_m: float = 8.0
    energy_price_eur_kwh: float = 0.10
    loss_factor: float = 0.5                   # yearly mean of I^2 / peak I^2 (loss load factor)
    years: int = 20
    discount_rate: float = 0.08
    objective: str = "capex"                   # "capex" | "toc" (capex + present value of losses)

    # --- network model (missing in the data -> assumptions) ------------------------
    mv_kV: float = 6.6
    mv_sc_MVA: float = 250.0
    trafo_kVA: dict = field(default_factory=lambda: {"PMCC-1": 2500.0, "EPMCC-1": 1600.0, "PMCC-3": 1600.0})
    trafo_vk_pct: float = 6.25
    trafo_vkr_pct: float = 1.0
    ltr_kVA: float = 400.0                     # 415/415 V lighting transformers
    ltr_vk_pct: float = 4.0

    def to_dict(self) -> dict:
        return asdict(self)

    # annuity factor for present value of yearly loss cost
    @property
    def pv_factor(self) -> float:
        r, n = self.discount_rate, self.years
        return n if r == 0 else (1 - (1 + r) ** -n) / r
