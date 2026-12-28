"""Thesis figures and tables from the pandapower studies (run make_pp_studies.py first).

fig_pp_validation.pdf      Ch5.1, part of the parity figure: pandapower load flow vs analytic engine
fig_pp_network.pdf          Ch5 network studies: (a) short circuit per board, (b) motor starting
generated/ch5_network_scen.tex, generated/app_h_tables.tex
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import re

import grid_tables  # same folder: grid lines for the generated tables
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ST = ROOT / "thesis" / "figures" / "studies"
FIG = ROOT / "thesis" / "figures"
GEN = ROOT / "thesis" / "generated"
for _d in (ST, FIG, GEN):
    _d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)
W = 5.9
C = {"blue": "#2c6e9b", "orange": "#d1793b", "green": "#3a8f6b", "red": "#b8453f", "grey": "#8c8c8c"}

# ---------------------------------------------------------------- validation (c), (d)
v = pd.read_csv(ST / "pp_vs_analytic.csv")
fig, ax = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw={"width_ratios": [1, 1.25]})
lab = {"DOL": "DOL motors", "VFD": "VFD motors", "POWER": "power/lighting"}
for t, col, mk in [("DOL", C["blue"], "o"), ("VFD", C["orange"], "^"), ("POWER", C["green"], "s")]:
    d = v[v.type == t]
    ax[0].scatter(
        d.vd_analytic_pct,
        d.vd_pandapower_pct,
        s=12,
        c=col,
        marker=mk,
        lw=0,
        alpha=0.85,
        label=f"{lab[t]} ({len(d)})",
    )
m = v[["vd_analytic_pct", "vd_pandapower_pct"]].max().max() * 1.05
ax[0].plot([0, m], [0, m], color="k", lw=0.8)
ax[0].set(
    xlabel="Analytic engine [%]",
    ylabel="pandapower load flow [%]",
    xlim=(0, m),
    ylim=(0, m),
    title="(c) Running VD, all loads at full load",
)
ax[0].legend(loc="lower right", frameon=False, handletextpad=0.2)
ax[1].hist(v.diff_pp, bins=22, color=C["blue"])
ax[1].axvline(v.diff_pp.mean(), color=C["red"], lw=0.9, ls="--")
ax[1].set(
    xlabel="pandapower minus analytic [pp]",
    ylabel="Feeders",
    title=f"(d) Difference (mean {v.diff_pp.mean():+.2f} pp)",
)
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "fig_pp_validation.pdf")
plt.close(fig)

# ---------------------------------------------------------------- network studies
sc = pd.read_csv(ST / "pp_short_circuit.csv")
ms = pd.read_csv(ST / "pp_motor_starting.csv")
ms["vd_pp"] = ms.U_board_pct - ms.U_terminal_pct
ms = ms.sort_values("vd_pp", ascending=False).head(12)
fig, ax = plt.subplots(1, 2, figsize=(W, 2.25), gridspec_kw={"width_ratios": [1, 1.15]})
lv = sc[sc.kV < 1].reset_index(drop=True)
x = np.arange(len(lv))
ax[0].bar(x - 0.2, lv.Ik_max_kA, 0.4, color=C["red"], label=r"$I_k''$ max")
ax[0].bar(x + 0.2, lv.Ik_min_kA, 0.4, color=C["blue"], label=r"$I_k''$ min")
ax[0].axhline(65, color="k", ls="--", lw=0.8)
ax[0].text(len(lv) - 0.5, 66.5, "65 kA rating", ha="right", fontsize=7)
ax[0].set_xticks(x, lv.board, rotation=45, ha="right", fontsize=7.5)
ax[0].set(ylabel="Current [kA]", ylim=(0, 75), title="(a) Short circuit at the 415 V boards")
ax[0].legend(frameon=False, loc="center right")
x = np.arange(len(ms))
ax[1].bar(x - 0.2, ms.vd_pp, 0.4, color=C["blue"], label="pandapower")
ax[1].bar(x + 0.2, ms.vd_start_sheet_pct, 0.4, color=C["orange"], label="calculation sheet")
ax[1].axhline(15, color=C["red"], ls="--", lw=0.8)
ax[1].text(len(ms) - 0.5, 15.4, "15 % limit", ha="right", fontsize=7, color=C["red"])
ax[1].set_xticks(x, ms.motor, rotation=45, ha="right", fontsize=7.5)
ax[1].set(ylabel="Starting VD of feeder [%]", ylim=(0, 23), title="(b) DOL motor starting")
ax[1].legend(frameon=False, loc="upper right", ncol=2)
fig.tight_layout(w_pad=1.2)
fig.savefig(FIG / "fig_pp_network.pdf")
plt.close(fig)

# ---------------------------------------------------------------- tables
s = pd.read_csv(ST / "pp_lf_scenarios.csv")
names = [
    "Normal operation (diversity 0.8, standby loads off)",
    "All running loads at full load",
    "Standby loads also on (diversity 0.8)",
    "PMCC-1 transformer of 1,600 kVA",
]
rows = "\n".join(
    f"{n} & {r.P_MW:.2f} / {r.Q_Mvar:.2f} & {r.losses_kW:.0f} & {r.V_min_pct:.1f} & {r.TR_PMCC1_loading_pct:.1f} & "
    f"{r.max_cable_loading_pct:.1f} & {r.cables_over_100pct} \\\\"
    for n, r in zip(names, s.itertuples(), strict=False)
)
(GEN / "ch5_network_scen.tex").write_text(
    r"""\begin{table}[H]
\caption{Load-flow scenarios of the case network (conventional design)}
\label{tab:lf-scen}
\centering
\footnotesize
\begin{tabularx}{\textwidth}{L{4.1cm}YYYYYY}
\toprule
\textbf{Scenario} & \textbf{Source P / Q (MW / Mvar)} & \textbf{Losses (kW)} & \textbf{Lowest voltage (\%)} & \textbf{TR PMCC-1 loading (\%)} & \textbf{Highest cable loading (\%)} & \textbf{Cables above 100\,\%} \\
\midrule
"""
    + rows
    + r"""
\bottomrule
\end{tabularx}
\source{Own analysis with pandapower (Newton-Raphson load flow). Transformer and source data assumed (Table~\ref{tab:assumptions}); cable loading relative to the derated ampacity.}
\end{table}
"""
)

ts = pd.read_csv(ST / "report_transformer.csv")
bus = pd.read_csv(ST / "report_bus.csv").set_index("bus")
tr_rows = "\n".join(
    f"{r.transformer} & {r.MVA * 1000:,.0f} & {r.P_hv_kW:,.1f} / {r.Q_hv_kvar:,.1f} & {r.I_hv_A:,.1f} & {r.I_lv_A:,.1f} & "
    f"{r.loading_pct:.1f} & {r.losses_kW:.2f} \\\\"
    if r.loading_pct > 0
    else f"{r.transformer} & {r.MVA * 1000:,.0f} & \\multicolumn{{5}}{{c}}{{standby, not loaded}} \\\\"
    for r in ts.itertuples()
)
b_rows = "\n".join(
    f"{b} & {bus.at[b, 'kV']:.3f} & {bus.at[b, 'U_pct']:.2f} & {r.Ik_max_kA:.2f} & {r.Ik_min_kA:.2f} & {r.ip_kA:.1f} \\\\"
    for b, r in zip(sc.board, sc.itertuples(), strict=False)
)
(GEN / "app_h_tables.tex").write_text(
    r"""\begin{table}[H]
\caption{Transformer results of the load flow (normal operation)}
\label{tab:app-trafo}
\centering
\footnotesize
\begin{tabularx}{\textwidth}{L{2.4cm}YYYYYY}
\toprule
\textbf{Transformer} & \textbf{Rating (kVA)} & \textbf{P / Q at HV side (kW / kvar)} & \textbf{Current HV (A)} & \textbf{Current LV (A)} & \textbf{Loading (\%)} & \textbf{Losses (kW)} \\
\midrule
"""
    + re.sub(r"(\d),(\d)", r"\1{,}\2", tr_rows)
    + r"""
\bottomrule
\end{tabularx}
\source{Own analysis with pandapower; ratings and impedances assumed (Table~\ref{tab:assumptions}).}
\end{table}

\begin{table}[H]
\caption{Board voltages and short-circuit currents}
\label{tab:app-boards}
\centering
\footnotesize
\begin{tabularx}{\textwidth}{L{2.4cm}YYYYY}
\toprule
\textbf{Board} & \textbf{Nominal voltage (kV)} & \textbf{Voltage, normal operation (\%)} & \textbf{$I_k''$ max (kA)} & \textbf{$I_k''$ min (kA)} & \textbf{$i_p$ (kA)} \\
\midrule
"""
    + b_rows
    + r"""
\bottomrule
\end{tabularx}
\source{Own analysis with pandapower; IEC~60909-0, maximum with $c = 1.1$, minimum with $c = 0.95$ and 80\,\% of the source fault level; motor contribution not included.}
\end{table}
"""
)
print("done")

grid_tables.main()
