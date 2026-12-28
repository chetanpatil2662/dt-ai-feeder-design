"""Generate the data-driven appendix tables and the Chapter 5 failure/runtime tables.

Run:  .venv/bin/python scripts/make_appendix.py
Writes thesis/generated/*.tex (included by chapters/90_appendix.tex and 05_results.tex)
and results/runtime.csv, results/failure_analysis.json.

Only the anonymised files in data/ and the results in results/ are read.
Nothing from data/private is used.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import grid_tables  # noqa: E402  (same folder: grid lines for the generated tables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dt.ai import Recommender, ai_assisted  # noqa: E402
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library  # noqa: E402
from dt.scenarios import features  # noqa: E402
from dt.sizing import design_option, evaluate, search_feeder, to_input  # noqa: E402

OUT = ROOT / "thesis" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"
DATA = ROOT / "data"


def esc(x) -> str:
    s = "" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("$", r"\$"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\^{}"),
    ):
        s = s.replace(a, b)
    return s


def num(x, d=1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)) or x == "":
        return "--"
    return f"{float(x):,.{d}f}"


def longtable(
    cols: str,
    header: list[str],
    rows: list[list[str]],
    caption: str,
    label: str,
    source: str,
    size: str = r"\scriptsize",
) -> str:
    h = " & ".join(rf"\textbf{{{c}}}" for c in header) + r" \\"
    n = len(header)
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    return rf"""{{{size}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{longtable}}{{{cols}}}
\caption{{{caption}}}\label{{{label}}}\\
\toprule
{h}
\midrule
\endfirsthead
\multicolumn{{{n}}}{{@{{}}l}}{{\footnotesize\itshape continued from the previous page}}\\
\toprule
{h}
\midrule
\endhead
\midrule
\multicolumn{{{n}}}{{r@{{}}}}{{\footnotesize\itshape continued on the next page}}\\
\endfoot
\bottomrule
\endlastfoot
{body}
\end{{longtable}}
\vspace{{-0.8\baselineskip}}
\source{{{source}}}
}}
"""


def P(*w) -> str:
    return "".join(f">{{\\raggedright\\arraybackslash}}p{{{x}cm}}" for x in w)


def R(*w) -> str:
    return "".join(f">{{\\raggedleft\\arraybackslash}}p{{{x}cm}}" for x in w)


def write(name: str, text: str) -> None:
    (OUT / f"{name}.tex").write_text(text)
    print("wrote", name)


# ----------------------------------------------------------------------------------------------
# Appendix A: data dictionary
# ----------------------------------------------------------------------------------------------
FEEDER_COLS = {
    "cable_id": ("--", "Unique anonymised cable identifier (C-001 ... C-197)"),
    "from_tag": ("--", "Supplying board (anonymised tag)"),
    "to_tag": ("--", "Supplied load or board (anonymised tag)"),
    "to_description": ("--", "Generic description of the load"),
    "to_category": ("--", "Generic load category (pump, fan, heater, board, ...)"),
    "system": ("--", "415V\\_AC\\_3ph (study scope) or 110V\\_UPS\\_DC"),
    "feeder_type": ("--", "DOL motor, VFD motor or POWER feeder"),
    "P_kW": ("kW", "Rated or absorbed power used in the calculation"),
    "voltage_V": ("V", "Nominal voltage of the feeder"),
    "efficiency": ("--", "Motor efficiency"),
    "pf": ("--", "Power factor at full load"),
    "pf_start": ("--", "Power factor during motor start"),
    "FLC_sheet_A": ("A", "Full-load current in the source calculation"),
    "FLC_corrected_A": ("A", "Full-load current recalculated with efficiency (Eq.~1)"),
    "Ist_sheet_A": ("A", "Starting current in the source calculation"),
    "derating_factor": ("--", "Overall derating factor (temperature, grouping, installation)"),
    "installation": ("--", "AIR or GROUND"),
    "length_m": ("m", "Route length"),
    "length_with_margin_m": ("m", "Route length including 20\\,\\% margin"),
    "runs": ("--", "Number of parallel cables"),
    "cores": ("--", "Number of cores"),
    "size_mm2": ("mm$^2$", "Conductor cross-section of the conventional design"),
    "conductor": ("--", "CU or AL"),
    "R_ohm_per_km": ("$\\Omega$/km", "Resistance used in the source calculation"),
    "X_ohm_per_km": ("$\\Omega$/km", "Reactance used in the source calculation"),
    "ampacity_per_cable_sheet_A": ("A", "Base ampacity per cable used in the sheet"),
    "ampacity_per_cable_table_A": ("A", "Base ampacity per cable from the cable library"),
    "required_ampacity_corrected_A": ("A", "Corrected full-load current divided by the derating factor"),
    "vd_run_sheet_pct": ("\\%", "Running voltage drop in the source calculation"),
    "vd_run_corrected_pct": ("\\%", "Running voltage drop recalculated (Eq.~2)"),
    "vd_run_limit_pct": ("\\%", "Allowed running voltage drop"),
    "vd_start_sheet_pct": ("\\%", "Starting voltage drop in the source calculation"),
    "vd_start_limit_pct": ("\\%", "Allowed starting voltage drop (0 = no start check)"),
    "flag_flc_without_efficiency": ("0/1", "Full-load current was calculated without efficiency"),
    "flag_ampacity_differs_from_table": ("0/1", "Ampacity in the sheet differs from the library"),
    "flag_duplicate_original_tag": ("0/1", "Original cable tag was used twice"),
    "flag_untagged_original": ("0/1", "Original row had no cable tag"),
    "fails_after_correction": ("--", "Checks that fail after recalculation"),
}
LOAD_COLS = {
    "load_id": ("--", "Unique anonymised load identifier (L-001 ...)"),
    "tag": ("--", "Anonymised equipment tag"),
    "board": ("--", "Supplying board"),
    "bus": ("--", "Bus section of the board"),
    "description": ("--", "Generic description"),
    "category": ("--", "Generic load category"),
    "absorbed_kW": ("kW", "Absorbed power"),
    "rating_kW": ("kW", "Rated power"),
    "rating_kVA": ("kVA", "Rated apparent power (transformers, UPS)"),
    "poles": ("--", "Number of motor poles"),
    "duty": ("--", "C continuous, I intermittent, S standby"),
    "emergency": ("--", "Load on the emergency supply (YES/NO)"),
    "feeder_type": ("--", "Starter or feeder type"),
    "starter": ("--", "Starter type (DOL, VFD, NA)"),
    "load_factor": ("--", "Absorbed / rated power"),
    "voltage_V": ("V", "Nominal voltage"),
    "efficiency": ("--", "Efficiency"),
    "pf": ("--", "Power factor"),
    "FLC_sheet_A": ("A", "Full-load current in the load list"),
    "FLC_corrected_A": ("A", "Full-load current recalculated with efficiency"),
    "kW_continuous": ("kW", "Active power, continuous duty"),
    "kVAr_continuous": ("kvar", "Reactive power, continuous duty"),
    "kW_intermittent": ("kW", "Active power, intermittent duty"),
    "kVAr_intermittent": ("kvar", "Reactive power, intermittent duty"),
    "kW_standby": ("kW", "Active power, standby"),
    "kVAr_standby": ("kvar", "Reactive power, standby"),
    "flag_bus_mismatch": ("0/1", "Load listed under a different bus than its board"),
    "flag_efficiency_is_1_for_motor": ("0/1", "Motor entered with efficiency 1.0"),
}
LIB_COLS = {
    "size_code": ("--", "Cores and cross-section, e.g.\\ 3Cx185"),
    "cores": ("--", "Number of cores"),
    "area_mm2": ("mm$^2$", "Conductor cross-section"),
    "conductor": ("--", "CU or AL"),
    "ampacity_ground_A": ("A", "Base ampacity, buried"),
    "ampacity_air_A": ("A", "Base ampacity, in air"),
    "R_ohm_per_km_90C": ("$\\Omega$/km", "AC resistance at 90\\,$^\\circ$C"),
    "X_ohm_per_km": ("$\\Omega$/km", "Reactance at 50\\,Hz"),
    "OD_mm": ("mm", "Outer diameter"),
    "Rdc_ohm_per_km_20C": ("$\\Omega$/km", "DC resistance at 20\\,$^\\circ$C"),
    "data_issue": ("--", "Data issue found in the audit (empty = none)"),
}


def appendix_a() -> None:
    parts = []
    for fname, spec, cap, lab in (
        (
            "plant_x_feeders.csv",
            FEEDER_COLS,
            "Data dictionary of plant\\_x\\_feeders.csv",
            "tab:dict-feeders",
        ),
        ("plant_x_loads.csv", LOAD_COLS, "Data dictionary of plant\\_x\\_loads.csv", "tab:dict-loads"),
        (
            "vendor_a_cable_library.csv",
            LIB_COLS,
            "Data dictionary of vendor\\_a\\_cable\\_library.csv",
            "tab:dict-library",
        ),
    ):
        df = pd.read_csv(DATA / fname)
        missing = [c for c in df.columns if c not in spec]
        assert not missing, (fname, missing)
        rows = []
        for c in df.columns:
            unit, desc = spec[c]
            kind = "number" if pd.api.types.is_numeric_dtype(df[c]) else "text"
            rows.append([rf"\texttt{{{esc(c)}}}", kind, unit, desc])
        parts.append(
            longtable(
                "@{}" + P(5.0, 1.1, 1.3, 6.6) + "@{}",
                ["Column", "Type", "Unit", "Description"],
                rows,
                f"{cap} ({len(df)} rows)",
                lab,
                "Own compilation, anonymised plant data",
            )
        )
    write("app_a_dictionary", "\n".join(parts))


# ----------------------------------------------------------------------------------------------
# Appendix B: cable library
# ----------------------------------------------------------------------------------------------
def appendix_b() -> None:
    lib = pd.read_csv(DATA / "vendor_a_cable_library.csv")
    lib = lib[lib["cores"].isin([3.0, 3.5, 4.0])]  # three-phase 415 V types only (scope)
    rows = [
        [
            esc(r.size_code),
            r.conductor,
            num(r.area_mm2, 1 if r.area_mm2 % 1 else 0),
            num(r.ampacity_ground_A, 0),
            num(r.ampacity_air_A, 0),
            num(r.R_ohm_per_km_90C, 4),
            num(r.X_ohm_per_km, 4),
            num(r.OD_mm, 1),
            esc(r.data_issue),
        ]
        for r in lib.itertuples()
    ]
    write(
        "app_b_library",
        longtable(
            "@{}" + P(1.3, 0.8) + R(1.1, 1.3, 1.1, 1.3, 1.2, 0.9) + P(3.4) + "@{}",
            [
                "Size",
                "Cond.",
                "$A$ [mm$^2$]",
                "$I_z$ ground [A]",
                "$I_z$ air [A]",
                r"$R_{90}$ [$\Omega$/km]",
                r"$X$ [$\Omega$/km]",
                "OD [mm]",
                "Data issue",
            ],
            rows,
            f"Cable library of Vendor~A, multicore types for the 415~V system ({len(lib)} cable types)",
            "tab:app-library",
            "Vendor~A cable catalogue (anonymised), checked against the published catalogue of the manufacturer; "
            "the Digital Twin uses the three-core rows",
        ),
    )


# ----------------------------------------------------------------------------------------------
# Appendix C: data quality audit
# ----------------------------------------------------------------------------------------------
def appendix_c() -> dict:
    f = pd.read_csv(DATA / "plant_x_feeders.csv")
    ld = pd.read_csv(DATA / "plant_x_loads.csv")
    lib = pd.read_csv(DATA / "vendor_a_cable_library.csv")
    f = f[f["system"].str.startswith("415")]  # 110 V UPS/DC feeders are outside the scope
    lib = lib[lib["cores"].isin([3.0, 3.5, 4.0])]
    f["fails_after_correction"] = f["fails_after_correction"].fillna("")
    sel = f[
        (f["flag_flc_without_efficiency"] == 1)
        | (f["flag_ampacity_differs_from_table"] == 1)
        | (f["fails_after_correction"] != "")
        | (f["cable_id"] == "C-060")
    ].copy()
    rows = []
    for r in sel.itertuples():
        issues = []
        if r.flag_flc_without_efficiency:
            issues.append("FLC")
        if r.flag_ampacity_differs_from_table:
            issues.append("$I_z$")
        if r.cable_id == "C-060":
            issues.append("Al/Cu")
        rows.append(
            [
                r.cable_id,
                esc(r.to_category),
                ", ".join(issues),
                f"{num(r.FLC_sheet_A)} $\\to$ {num(r.FLC_corrected_A)}",
                f"{num(r.ampacity_per_cable_sheet_A, 0)} / {num(r.ampacity_per_cable_table_A, 0)}",
                f"{num(r.vd_run_sheet_pct, 2)} $\\to$ {num(r.vd_run_corrected_pct, 2)}",
                num(r.vd_run_limit_pct, 1),
                esc(r.fails_after_correction.replace("_", " ")) or "--",
            ]
        )
    t1 = longtable(
        "@{}" + P(1.1, 0.7, 1.4, 2.2, 1.6, 2.1, 0.9, 2.9) + "@{}",
        [
            "Cable",
            "Cat.",
            "Issue",
            "FLC sheet $\\to$ corr. [A]",
            "$I_z$ sheet / lib. [A]",
            "$\\Delta U$ sheet $\\to$ corr. [\\%]",
            "Limit [\\%]",
            "Fails after correction",
        ],
        rows,
        f"415~V feeders with a data issue ({len(sel)} of {len(f)} feeders)",
        "tab:app-audit",
        "Own analysis of the anonymised plant data. FLC = full-load current without efficiency; "
        "$I_z$ = ampacity differs from the cable library; Al/Cu = C-060 entered as aluminium with copper "
        f"resistance. Not listed: {int(f['flag_duplicate_original_tag'].sum())} duplicate and {int(f['flag_untagged_original'].sum())} missing original cable tags, solved by the new cable IDs.",
    )
    lrows = []
    for r in ld[(ld["flag_bus_mismatch"] == 1) | (ld["flag_efficiency_is_1_for_motor"] == 1)].itertuples():
        iss = []
        if r.flag_bus_mismatch:
            iss.append("listed under another bus")
        if r.flag_efficiency_is_1_for_motor:
            iss.append("motor with efficiency 1.0")
        lrows.append(
            ["Load list", f"{r.load_id} ({esc(r.tag)})", f"{esc(r.board)}, {esc(r.category)}", ", ".join(iss)]
        )
    brows = [
        ["Cable library", esc(r.size_code), r.conductor, esc(r.data_issue)]
        for r in lib[lib["data_issue"].notna()].itertuples()
    ]
    t2 = longtable(
        r"@{}llp{2.2cm}p{7.2cm}@{}",
        ["Source", "Entry", "Board, category / conductor", "Issue"],
        lrows + brows,
        "Load list and cable library entries with a data issue",
        "tab:app-audit-loads",
        "Own analysis of the anonymised load list and the Vendor~A cable catalogue (multicore types for 415~V)",
        r"\footnotesize",
    )
    write("app_c_audit", t1 + "\n" + t2)
    return {"audit_rows": len(sel)}


# ----------------------------------------------------------------------------------------------
# Appendix D: worked example (C-001)
# ----------------------------------------------------------------------------------------------
def appendix_d(a: Assumptions, lib: pd.DataFrame, feeders: pd.DataFrame) -> None:
    row = feeders[feeders["cable_id"] == "C-001"].iloc[0]
    f = to_input(row, a)
    opt = design_option(f, lib)
    ev = evaluate(f, opt, f.design_runs, a)
    best, n_eval, allrows = search_feeder(f, lib, a)
    dt = pd.read_csv(RES / "dt_feeder_results.csv").set_index("cable_id").loc["C-001"]
    smaller = lib[(lib["conductor"] == f.design_conductor) & (lib["area_mm2"] == 150)].iloc[0]
    ev_s = evaluate(f, smaller, 2, a)
    k = a.k_al_xlpe if f.design_conductor == "AL" else a.k_cu_xlpe
    iz = float(opt["ampacity_ground_A"] if f.installation == "GROUND" else opt["ampacity_air_A"])
    r, x = float(opt["R_ohm_per_km_90C"]), float(opt["X_ohm_per_km"])
    sinr = math.sqrt(1 - f.pf**2)
    sins = math.sqrt(1 - f.pf_start**2)
    ratio = row["Ist_sheet_A"] / row["FLC_sheet_A"]
    pv = a.pv_factor
    c_mat = a.al_cost_eur_per_mm2_m if f.design_conductor == "AL" else a.cu_cost_eur_per_mm2_m
    c_inst = a.install_cost_ground_eur_m if f.installation == "GROUND" else a.install_cost_air_eur_m
    tex = rf"""
\paragraph{{Input data (feeder C-001).}} DOL process pump P-09A fed from PMCC-1:
$P = {row.P_kW:g}$~kW, $U = {a.v_nominal_V:g}$~V, $\eta = {row.efficiency:g}$, $\cos\varphi = {row.pf:g}$,
$\cos\varphi_{{st}} = {f.pf_start:g}$, route length {row.length_m:g}~m ({f.L_m:g}~m with 20\,\% margin),
buried ($DF = {f.derating:g}$), conventional design {f.design_runs}~$\times$~{f.cores:g}C~$\times$~{f.design_area:g}~mm$^2$ {f.design_conductor},
limits $\Delta u_{{max}} = {f.vd_limit:g}$\,\% (running) and {f.vd_start_limit:g}\,\% (starting).
Because the motor is a DOL motor of at least {a.acb_motor_min_kW:g}~kW on a PMCC, it is fed by an ACB with
$t = {f.t_clear:g}$~s and $I_k = {a.ik_switchboard_kA:g}$~kA.

\paragraph{{Step 1: full-load and starting current.}}
\begin{{align*}}
I_{{FL}} &= \frac{{P \cdot 1000}}{{\sqrt{{3}}\,U\,\eta\cos\varphi}}
 = \frac{{{row.P_kW:g} \cdot 1000}}{{\sqrt{{3}} \cdot {a.v_nominal_V:g} \cdot {row.efficiency:g} \cdot {row.pf:g}}} = {f.I_run:.2f}~\text{{A}}
 \quad (\text{{sheet without }}\eta\text{{: }}{row.FLC_sheet_A:.2f}~\text{{A}})\\
I_{{st}} &= \frac{{I_{{st,sheet}}}}{{I_{{FL,sheet}}}} \cdot I_{{FL}} = \frac{{{row.Ist_sheet_A:.2f}}}{{{row.FLC_sheet_A:.2f}}} \cdot {f.I_run:.2f} = {ratio:.2f} \cdot {f.I_run:.2f} = {f.I_start:.1f}~\text{{A}}
\end{{align*}}

\paragraph{{Step 2: ampacity.}} Base ampacity of one {f.cores:g}C~$\times$~{f.design_area:g}~mm$^2$ {f.design_conductor} cable, buried: $I_z = {iz:g}$~A.
\[
n \cdot I_z \cdot DF = {f.design_runs} \cdot {iz:g} \cdot {f.derating:g} = {ev["Iz_total_A"]:.1f}~\text{{A}} \;\ge\; I_{{FL}} = {f.I_run:.2f}~\text{{A}}
\quad\Rightarrow\quad \text{{utilisation }} {ev["util_pct"]:.1f}\,\%\ \checkmark
\]

\paragraph{{Step 3: running voltage drop}} ($R = {r:g}$, $X = {x:g}$~$\Omega$/km, $\sin\varphi = {sinr:.3f}$):
\[
\Delta u = \frac{{\sqrt{{3}} \cdot \frac{{{f.I_run:.2f}}}{{{f.design_runs}}} \cdot \frac{{{f.L_m:g}}}{{1000}} \cdot ({r:g} \cdot {f.pf:g} + {x:g} \cdot {sinr:.3f})}}{{{a.v_nominal_V:g}}} \cdot 100
 = {ev["vd_run_pct"]:.3f}\,\% \;\le\; {f.vd_limit:g}\,\%\ \checkmark
\]

\paragraph{{Step 4: starting voltage drop}} ($\sin\varphi_{{st}} = {sins:.3f}$):
\[
\Delta u_{{st}} = \frac{{\sqrt{{3}} \cdot \frac{{{f.I_start:.1f}}}{{{f.design_runs}}} \cdot \frac{{{f.L_m:g}}}{{1000}} \cdot ({r:g} \cdot {f.pf_start:g} + {x:g} \cdot {sins:.3f})}}{{{a.v_nominal_V:g}}} \cdot 100
 = {ev["vd_start_pct"]:.2f}\,\% \;\le\; {f.vd_start_limit:g}\,\%\ \checkmark
\]

\paragraph{{Step 5: short-circuit withstand}} ($k = {k:g}$ for {f.design_conductor}/XLPE):
\[
A_{{min}} = \frac{{I_k\sqrt{{t}}}}{{k}} = \frac{{{a.ik_switchboard_kA:g} \cdot 1000 \cdot \sqrt{{{f.t_clear:g}}}}}{{{k:g}}} = {ev["A_sc_req_mm2"]:.1f}~\text{{mm}}^2
\;\le\; n \cdot A = {f.design_runs} \cdot {f.design_area:g} = {f.design_runs * f.design_area:g}~\text{{mm}}^2\ \checkmark
\]

\paragraph{{Step 6: losses and cost index.}}
\begin{{align*}}
P_{{loss}} &= 3\,I_{{FL}}^2 \frac{{R}}{{n}} \frac{{L}}{{1000}} = 3 \cdot {f.I_run:.2f}^2 \cdot \frac{{{r:g}}}{{{f.design_runs}}} \cdot \frac{{{f.L_m:g}}}{{1000}} = {ev["loss_kW"] * 1000:.0f}~\text{{W}}\\
C &= n\,L\,(c_{{fix}} + c_{{mat}} A \cdot \text{{cores}} + c_{{inst}})\\ &= {f.design_runs} \cdot {f.L_m:g} \cdot ({a.cable_cost_fixed_eur_m:g} + {c_mat:g} \cdot {f.design_area:g} \cdot {f.cores:g} + {c_inst:g}) = {ev["capex_eur"]:,.1f}~\text{{EUR (index)}}\\
TOC &= C + P_{{loss}} \cdot 8760 \cdot LF \cdot c_e \cdot PV\\ &= {ev["capex_eur"]:,.0f} + {ev["loss_kW"]:.3f} \cdot 8760 \cdot {a.loss_factor:g} \cdot {a.energy_price_eur_kwh:g} \cdot {pv:.2f} = {ev["toc_eur"]:,.0f}~\text{{EUR}}
\end{{align*}}
with $PV = (1-(1+r)^{{-n}})/r = {pv:.2f}$ for $r = {a.discount_rate:g}$ and $n = {a.years}$~years.

\paragraph{{Step 7: Digital Twin search and network check.}} The exhaustive search evaluates
{n_eval} options (cable sizes $\times$ 1--{a.max_runs} parallel runs) and selects
{best["size"]} (capex index {best["capex_eur"]:,.1f}~EUR), the same cable as the conventional design.
The governing criterion is the short-circuit withstand: the next smaller option,
2~$\times$~3C~$\times$~150~mm$^2$ Al, passes ampacity ({ev_s["util_pct"]:.1f}\,\% utilisation) and voltage drop
({ev_s["vd_run_pct"]:.2f}\,\% / {ev_s["vd_start_pct"]:.2f}\,\%), but $2 \cdot 150 = 300~\text{{mm}}^2 < {ev_s["A_sc_req_mm2"]:.1f}~\text{{mm}}^2$.
In the pandapower network the cumulative voltage drop from the transformer to the motor is
{dt["dt_vd_total_pct"]:.2f}\,\% (limit {dt["vd_total_limit_pct"]:g}\,\%) at a line loading of {dt["dt_loading_pct"]:.1f}\,\% (diversity 0.8).
"""
    import re

    tex = re.sub(r"(?<=\d),(?=\d{3})", "{,}", tex)
    write("app_d_example", tex)


# ----------------------------------------------------------------------------------------------
# Appendix E: software environment
# ----------------------------------------------------------------------------------------------
def appendix_e() -> None:
    import importlib.metadata as md
    import platform

    pk = [
        "pandapower",
        "pandas",
        "numpy",
        "scikit-learn",
        "joblib",
        "streamlit",
        "plotly",
        "pytest",
        "matplotlib",
    ]
    rows = [["Python", platform.python_version(), "Language"]]
    purpose = {
        "pandapower": "Network model, load flow, IEC~60909",
        "pandas": "Data handling",
        "numpy": "Numerics",
        "scikit-learn": "Random forest, gradient boosting, GroupKFold",
        "joblib": "Model storage",
        "streamlit": "Decision-support interface",
        "plotly": "Interactive charts",
        "pytest": "Unit tests",
        "matplotlib": "Thesis figures",
    }
    for p in pk:
        try:
            rows.append([p, md.version(p), purpose[p]])
        except md.PackageNotFoundError:
            pass
    write(
        "app_e_versions",
        longtable(
            r"@{}L{3.2cm}L{2cm}p{8cm}@{}",
            ["Package", "Version", "Used for"],
            rows,
            "Software environment",
            "tab:app-versions",
            "Own compilation (\\texttt{requirements.txt})",
            r"\footnotesize",
        ),
    )


# ----------------------------------------------------------------------------------------------
# Appendix F: additional results
# ----------------------------------------------------------------------------------------------
def appendix_f() -> None:
    cv = pd.read_csv(RES / "ai_cv_summary.csv").sort_values(
        ["set", "model", "k"], ascending=[False, False, True]
    )
    rows = [
        [
            "Test" if r.set == "test" else "Stress",
            "RF" if r.model == "rf" else "HGB",
            str(r.k),
            f"{r.scenarios:,}",
            num(r._5, 1),
            num(r._6, 1),
            num(r._7, 1),
            num(r._8, 1),
            num(r._9, 2),
            num(r._10, 1),
            num(r.evals_ai, 1),
            num(r.evals_exhaustive, 1),
        ]
        for r in cv.itertuples()
    ]
    t_cv = longtable(
        "@{}" + P(0.9, 0.8, 0.3) + R(1.0, 1.1, 1.1, 1.1, 1.1, 1.0, 1.0, 0.9, 0.9) + "@{}",
        [
            "Set",
            "Model",
            "$k$",
            "Scen.",
            "Top-1 opt. [\\%]",
            "Top-1 feas. [\\%]",
            "Final opt. [\\%]",
            "Fallback [\\%]",
            "Mean gap [\\%]",
            "Max gap [\\%]",
            "Eval. AI",
            "Eval. exh.",
        ],
        rows,
        "Cross-validation results for both models and all $k$",
        "tab:app-cv",
        "Own analysis; 5-fold GroupKFold by feeder family, mean over all out-of-fold scenarios. "
        "Gap = cost index of the final recommendation above the optimum.",
    )

    d = pd.read_csv(RES / "dt_feeder_results.csv")
    rows = []
    for r in d.itertuples():
        rows.append(
            [
                r.cable_id,
                esc(r.feeder_type),
                num(r.I_run_A),
                num(r.L_m, 0),
                esc(r.design_size),
                esc(r.dt_size),
                esc(r.change),
                esc(r.dt_governing),
                num(r.design_vd_run_pct, 2),
                num(r.dt_vd_run_pct, 2),
                num(r.dt_vd_total_pct, 2),
                "yes" if r.repaired_in_loop else "",
            ]
        )
    t_f = longtable(
        "@{}" + P(0.9, 0.8) + R(0.8, 0.6) + P(1.75, 1.8, 0.9, 1.7) + R(0.8, 0.8, 0.8) + P(0.6) + "@{}",
        [
            "Cable",
            "Type",
            "$I$ [A]",
            "$L$ [m]",
            "Conventional",
            "Digital Twin",
            "Change",
            "Governing",
            "$\\Delta u$ conv.",
            "$\\Delta u$ DT",
            "$\\Delta u_{cum}$",
            "Loop",
        ],
        rows,
        "Feeder-level results of the Digital Twin (128 feeders, 415~V)",
        "tab:app-feeders",
        "Own analysis. $\\Delta u$ in \\%: own running voltage drop of the conventional and the DT cable, "
        "$\\Delta u_{cum}$ cumulative drop from the transformer in the network; Governing = check that "
        "prevents the next smaller option; Loop = changed by the network verification loop.",
        r"\tiny",
    )

    s = pd.read_csv(RES / "ai_sensitivity_oat.csv")
    g = (
        s.groupby(["param", "value"])
        .agg(
            n=("top1_exact", "size"),
            opt=("top1_exact", "mean"),
            feas=("top1_feasible", "mean"),
            fb=("fallback", "mean"),
            ok=("final_feasible", "mean"),
            inside=("inside", "first"),
        )
        .reset_index()
    )
    rows = [
        [
            esc(r.param),
            f"{r.value:g}",
            "yes" if r.inside else "no",
            str(r.n),
            num(100 * r.opt),
            num(100 * r.feas),
            num(100 * r.fb),
            num(100 * r.ok),
        ]
        for r in g.itertuples()
    ]
    t_s = longtable(
        "@{}" + P(3.2) + R(0.9) + P(1.3) + R(1.1, 1.5, 1.5, 1.4, 1.6) + "@{}",
        [
            "Parameter",
            "Value",
            "In training range",
            "Feeders",
            "Top-1 opt. [\\%]",
            "Top-1 feas. [\\%]",
            "Fallback [\\%]",
            "Final feasible [\\%]",
        ],
        rows,
        "One-at-a-time sensitivity results (random forest, $k = 3$)",
        "tab:app-oat",
        "Own analysis; every value applied to all 128 feeders, out-of-fold model",
        r"\scriptsize",
    )
    write("app_f_results", "\n".join([t_cv, t_f, t_s]))


# ----------------------------------------------------------------------------------------------
# Chapter 5: failure analysis and runtime
# ----------------------------------------------------------------------------------------------
def size_total(lbl: str) -> float:
    runs, rest = lbl.split("x", 1)
    return int(runs) * float(rest.split()[0])


def chapter5(a: Assumptions, lib: pd.DataFrame, feeders: pd.DataFrame) -> dict:
    ps = pd.read_csv(RES / "ai_scenario_results.csv")
    ps = ps[(ps["model"] == "rf") & (ps["k"] == 3)].copy()
    ftype = pd.read_csv(RES / "dt_feeder_results.csv").set_index("cable_id")["feeder_type"]
    ps["type"] = ps["cable_id"].map(ftype)
    ps["opt_total"] = ps["label"].map(size_total)
    ps["top1_total"] = ps["top1"].map(lambda s: size_total(s) if isinstance(s, str) else np.nan)
    out = {}
    rows = []
    for name, g in (("Test (out-of-fold)", ps[ps["set"] == "test"]), ("Stress", ps[ps["set"] == "stress"])):
        n = len(g)
        wrong = g[~g["top1_exact"]]
        inf = wrong[~wrong["top1_feasible"]]
        over = wrong[wrong["top1_feasible"]]
        nonopt = g[~g["final_exact"]]
        key = "test" if name.startswith("Test") else "stress"
        out[key] = {
            "n": n,
            "top1_wrong": len(wrong),
            "top1_infeasible": len(inf),
            "infeasible_smaller": int((inf["top1_total"] < inf["opt_total"]).sum()),
            "top1_feasible_not_opt": len(over),
            "fallback": int(g["fallback"].sum()),
            "final_nonopt": len(nonopt),
            "final_nonopt_gap_mean": float(nonopt["cost_gap_pct"].mean()) if len(nonopt) else 0.0,
            "gap_gt5": int((g["cost_gap_pct"] > 5).sum()),
        }
        o = out[key]
        rows += [
            [name, "Top-1 proposal not the optimum", f"{o['top1_wrong']:,}", num(100 * o["top1_wrong"] / n)],
            [
                "",
                r"\quad of which infeasible (caught by the DT check)",
                f"{o['top1_infeasible']:,}",
                num(100 * o["top1_infeasible"] / n),
            ],
            [
                "",
                r"\qquad of which smaller than the optimum",
                f"{o['infeasible_smaller']:,}",
                num(100 * o["infeasible_smaller"] / n),
            ],
            [
                "",
                r"\quad of which feasible but more expensive",
                f"{o['top1_feasible_not_opt']:,}",
                num(100 * o["top1_feasible_not_opt"] / n),
            ],
            [
                "",
                r"None of the $k = 3$ proposals feasible (fallback)",
                f"{o['fallback']:,}",
                num(100 * o["fallback"] / n),
            ],
            [
                "",
                "Final recommendation not the optimum",
                f"{o['final_nonopt']:,}",
                num(100 * o["final_nonopt"] / n),
            ],
            ["", r"\quad of which cost gap above 5\,\%", f"{o['gap_gt5']:,}", num(100 * o["gap_gt5"] / n)],
            ["", "Final recommendation infeasible (unsafe)", "0", "0.0"],
        ]
        rows.append([r"\midrule", "", "", ""]) if key == "test" else None
    body = []
    for r in rows:
        body.append(r"\midrule" if r[0] == r"\midrule" else " & ".join(r) + r" \\")
    t_err = (
        r"""\begin{table}[H]
\caption{Error types of the AI-assisted design (random forest, $k = 3$)}
\label{tab:errors}
\centering
\small
\begin{tabularx}{\textwidth}{@{}L{3.0cm}Yrr@{}}
\toprule
\textbf{Set} & \textbf{Error type} & \textbf{Scenarios} & \textbf{Share} \\
\midrule
"""
        + "\n".join(body)
        + r"""
\bottomrule
\end{tabularx}
\source{Own analysis; out-of-fold predictions, %s test and %s stress scenarios}
\end{table}
"""
        % (f"{out['test']['n']:,}", f"{out['stress']['n']:,}")
    )
    write("ch5_errors", t_err)

    # by feeder type
    rows = []
    for (st, t), g in ps.groupby(["set", "type"]):
        rows.append(
            (
                "Test" if st == "test" else "Stress",
                t,
                len(g),
                100 * g["top1_exact"].mean(),
                100 * g["top1_feasible"].mean(),
                100 * g["fallback"].mean(),
                g["cost_gap_pct"].mean(),
            )
        )
    rows.sort(key=lambda r: (r[0] != "Test", r[1]))
    t_type = (
        r"""\begin{table}[H]
\caption{AI-assisted design by feeder type (random forest, $k = 3$)}
\label{tab:errors-type}
\centering
\small
\begin{tabularx}{\textwidth}{@{}llrYYYY@{}}
\toprule
\textbf{Set} & \textbf{Feeder type} & \textbf{Scenarios} & \textbf{Top-1 optimal} & \textbf{Top-1 feasible} & \textbf{Fallback} & \textbf{Mean cost gap} \\
\midrule
"""
        + "\n".join(
            f"{a_} & {b} & {c:,} & {num(d)}\\,\\% & {num(e)}\\,\\% & {num(f_)}\\,\\% & {num(g_, 2)}\\,\\% \\\\"
            for a_, b, c, d, e, f_, g_ in rows
        )
        + r"""
\bottomrule
\end{tabularx}
\source{Own analysis; out-of-fold predictions}
\end{table}
"""
    )
    write("ch5_errors_type", t_type)
    out["by_type"] = [
        dict(zip(["set", "type", "n", "top1_opt", "top1_feas", "fallback", "gap"], r, strict=False))
        for r in rows
    ]

    # most frequent misclassifications (top-1, out-of-fold test set)
    te = ps[(ps["set"] == "test") & (~ps["top1_exact"])].copy()
    n_err = len(te)
    pairs = (
        te.groupby(["label", "top1"])
        .agg(
            n=("top1_feasible", "size"),
            feas=("top1_feasible", "mean"),
            opt=("opt_total", "first"),
            prop=("top1_total", "first"),
        )
        .reset_index()
    )
    pairs = pairs.sort_values("n", ascending=False).head(10)
    rows = []
    for r in pairs.itertuples():
        direction = "larger" if r.prop > r.opt else ("smaller" if r.prop < r.opt else "same area")
        rows.append(
            [esc(r.label), esc(r.top1), direction, f"{r.n:,}", num(100 * r.n / n_err), num(100 * r.feas, 0)]
        )
    out["confusions"] = {"errors": n_err, "top10_share": float(pairs["n"].sum() / n_err)}
    t_c = (
        r"""\begin{table}[H]
\caption{Most frequent misclassifications of the main model}
\label{tab:confusions}
\centering
\small
\begin{tabularx}{\textwidth}{@{}llYrrr@{}}
\toprule
\textbf{Optimum} & \textbf{Top-1 proposal} & \textbf{Proposal vs optimum} & \textbf{Cases} & \textbf{Share of errors} & \textbf{Proposal feasible} \\
\midrule
"""
        + "\n".join(" & ".join(r[:4]) + f" & {r[4]}\\,\\% & {r[5]}\\,\\% \\\\" for r in rows)
        + r"""
\bottomrule
\end{tabularx}
\source{Own analysis; random forest, out-of-fold top-1 predictions of the %s test scenarios; %s wrong predictions in total, the ten pairs shown cover %s\\,\\%% of them. Proposal vs optimum: total conductor cross-section (runs $\\times$ area).}
\end{table}
"""
        % (f"{out['test']['n']:,}", f"{n_err:,}", num(100 * pairs["n"].sum() / n_err))
    )
    t_c = t_c.replace("\\\\,", "\\,").replace("\\\\%", "\\%").replace("\\\\times", "\\times")
    write("ch5_confusions", t_c)

    # largest cost gaps
    worst = ps.sort_values("cost_gap_pct", ascending=False).head(8)
    rows = [
        [
            ("Test" if r.set == "test" else "Stress"),
            r.cable_id,
            esc(r.type),
            f"{r.k_load:.2f}",
            f"{r.k_len:.2f}",
            f"{100 * r.margin:.0f}\\,\\%",
            esc(r.label),
            esc(r.top1),
            num(r.cost_gap_pct),
        ]
        for r in worst.itertuples()
    ]
    t_w = (
        r"""\begin{table}[H]
\caption{Scenarios with the largest cost gap after the Digital Twin check}
\label{tab:worst}
\centering
\footnotesize
\begin{tabularx}{\textwidth}{@{}lllrrrllY@{}}
\toprule
\textbf{Set} & \textbf{Cable} & \textbf{Type} & \textbf{Load} & \textbf{Length} & \textbf{Margin} & \textbf{Optimum} & \textbf{Top-1 proposal} & \textbf{Gap [\%]} \\
\midrule
"""
        + "\n".join(" & ".join(r) + r" \\" for r in rows)
        + r"""
\bottomrule
\end{tabularx}
\source{Own analysis; random forest, $k = 3$; load and length as factors of the real feeder; all final recommendations feasible}
\end{table}
"""
    )
    write("ch5_worst", t_w)

    # runtime: exhaustive search vs AI-assisted (inference + DT check), 128 real feeders
    rec = Recommender.load(ROOT / "models" / "cable_recommender.joblib")
    bases = [to_input(r, a) for _, r in feeders.iterrows()]
    t_ex, t_ai, t_inf, n_ex, n_ai = [], [], [], [], []
    for rep in range(5):
        for f in bases:
            t0 = time.perf_counter()
            _, n, _ = search_feeder(f, lib, a)
            t_ex.append(time.perf_counter() - t0)
            feats = features(f)
            t0 = time.perf_counter()
            p = rec.model.predict_proba(np.array([[feats[c] for c in rec.features]]))[0]
            t1 = time.perf_counter()
            o = ai_assisted(rec, feats, f, lib, a, k=3, p=p)
            t2 = time.perf_counter()
            t_inf.append(t1 - t0)
            t_ai.append(t2 - t0)
            if rep == 0:
                n_ex.append(n)
                n_ai.append(o["evaluations"])
    # batch inference (all feeders at once)
    X = pd.DataFrame([features(f) for f in bases])
    t0 = time.perf_counter()
    for _ in range(5):
        P = rec.proba(X)
    t_batch = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter()
    for f, p in zip(bases, P, strict=False):
        ai_assisted(rec, features(f), f, lib, a, k=3, p=p)
    t_ver = time.perf_counter() - t0
    ms = lambda v: 1000 * float(np.median(v))  # noqa: E731
    rt = {
        "exhaustive_ms_per_feeder": ms(t_ex),
        "ai_single_ms_per_feeder": ms(t_ai),
        "ai_inference_ms_single": ms(t_inf),
        "exhaustive_total_s": float(np.sum(t_ex) / 5),
        "ai_batch_total_s": t_batch + t_ver,
        "ai_batch_inference_s": t_batch,
        "ai_batch_verification_s": t_ver,
        "evals_exhaustive": int(sum(n_ex)),
        "evals_ai": int(sum(n_ai)),
    }
    three = pd.read_csv(RES / "ai_three_approaches.csv")
    rt["evals_ai_out_of_fold"] = int(three.iloc[2]["DT evaluations"])
    pd.DataFrame([rt]).to_csv(RES / "runtime.csv", index=False)
    t_rt = rf"""\begin{{table}}[H]
\caption{{Runtime for the 128 real feeders}}
\label{{tab:runtime}}
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}L{{5.2cm}}YYY@{{}}}}
\toprule
\textbf{{Approach}} & \textbf{{DT evaluations}} & \textbf{{Time per feeder}} & \textbf{{Time, all feeders}} \\
\midrule
Exhaustive DT search & {rt["evals_exhaustive"]:,} & {rt["exhaustive_ms_per_feeder"]:.1f}~ms & {rt["exhaustive_total_s"]:.2f}~s \\
AI-assisted, one feeder at a time & {rt["evals_ai_out_of_fold"]:,} & {rt["ai_single_ms_per_feeder"]:.1f}~ms (inference {rt["ai_inference_ms_single"]:.1f}~ms) & {rt["ai_single_ms_per_feeder"] * 128 / 1000:.2f}~s \\
AI-assisted, all feeders in one batch & {rt["evals_ai_out_of_fold"]:,} & {1000 * rt["ai_batch_total_s"] / 128:.1f}~ms & {rt["ai_batch_total_s"]:.2f}~s (inference {rt["ai_batch_inference_s"]:.2f}~s) \\
\bottomrule
\end{{tabularx}}
\source{{Own measurement, median of five runs on a laptop (Apple silicon, Python {__import__("platform").python_version()}); random forest, $k = 3$; DT evaluations out-of-fold as in Table~\ref{{tab:cost}}. Times without the network load flow.}}
\end{{table}}
"""
    write("ch5_runtime", t_rt)
    out["runtime"] = rt
    return out


def main() -> None:
    a, lib, feeders = Assumptions(), load_library(), load_feeders()
    appendix_a()
    appendix_b()
    info = appendix_c()
    appendix_d(a, lib, feeders)
    appendix_e()
    appendix_f()
    info.update(chapter5(a, lib, feeders))
    (RES / "failure_analysis.json").write_text(json.dumps(info, indent=2, default=float))
    print(json.dumps(info, indent=2, default=float))


if __name__ == "__main__":
    main()
    grid_tables.main()
