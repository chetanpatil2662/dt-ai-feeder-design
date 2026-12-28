"""Further pandapower studies of the 415 V case network (figures + result tables).

 1 voltage profile along the feeders (pandapower.plotting.plot_voltage_profile)
 2 load-flow scenarios: normal / all loads at full load / standby loads on / 1,600 kVA PMCC-1 transformer
 3 equipment loading: transformers and cables
 4 short circuit: I_k'' max and min and i_p per board against the 65 kA rating
 5 motor starting study: voltage at motor terminal and board during DOL starting
 6 comparison pandapower load flow vs analytic sizing engine (feeder voltage drop)
 7 result reports (bus, branch, transformer) as CSV and A4 table pages
 8 interactive plotly network (HTML)

Run:  .venv/bin/python scripts/make_pp_studies.py
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.plotting as plot
import pandapower.shortcircuit as sc
import pandapower.topology as top
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library, load_loads  # noqa: E402
from dt.network import build_network, cable_choice_from, standby_from_load_list  # noqa: E402
from dt.sizing import size_all  # noqa: E402

OUT = ROOT / "thesis" / "figures" / "studies"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)
C1, C2, C3, C4 = "#2c6e9b", "#d1793b", "#3a8f6b", "#b8453f"
BOARDS = ["PMCC-1", "EPMCC-1", "PMCC-3", "MCC-1", "ASB-1", "LDB-1", "ELDB-1"]

a = Assumptions()
F = load_feeders()
lib = load_library()
CHOICE = cable_choice_from(size_all(F, lib, a), lib, "design")
STANDBY = standby_from_load_list(load_loads())


def make(diversity=0.8, standby=True, tr1=None):
    aa = Assumptions(**{**a.__dict__, "trafo_kVA": {**a.trafo_kVA, **({"PMCC-1": tr1} if tr1 else {})}})
    net = build_network(F, CHOICE, aa, diversity, STANDBY if standby else set())
    pp.runpp(net, algorithm="nr", init="flat", calculate_voltage_angles=False, numba=False)
    return net


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def board_v(net):
    return {b: net.res_bus.vm_pu[net["bus_of"][b]] * 100 for b in BOARDS}


net = make()

# ------------------------------------------------------------------ 1 voltage profile
fig, ax = plt.subplots(figsize=(7.2, 3.6))
plot.plot_voltage_profile(
    net,
    ax=ax,
    plot_transformers=True,
    line_color="#9a9a9a",
    trafo_color=C4,
    bus_colors=C1,
    bus_size=3,
    xlabel="Distance from the 6.6 kV source [km]",
    ylabel="Voltage [p.u.]",
)
ax.axhline(0.92, color=C4, ls="--", lw=0.8)
ax.text(
    ax.get_xlim()[1],
    0.921,
    "  8 % cumulative limit (motor/power)",
    color=C4,
    fontsize=7,
    ha="right",
    va="bottom",
)
ax.axhline(0.94, color=C2, ls=":", lw=0.8)
ax.text(ax.get_xlim()[1], 0.941, "  6 % limit (lighting)", color=C2, fontsize=7, ha="right", va="bottom")
ax.set_title("Voltage profile of the 415 V network (pandapower load flow, normal operation)", fontsize=9)
save(fig, "pp_voltage_profile")

# ------------------------------------------------------------------ 2 load-flow scenarios
cases = {
    "Normal (diversity 0.8,\nstandby off)": make(),
    "All running loads\nat full load": make(1.0, True),
    "Standby loads also on\n(diversity 0.8)": make(0.8, False),
    "PMCC-1 transformer\n1,600 kVA": make(0.8, True, 1600.0),
}
vtab = pd.DataFrame({k: board_v(n) for k, n in cases.items()})
fig, ax = plt.subplots(figsize=(7.2, 3.4))
xb = np.arange(len(BOARDS))
w = 0.2
for i, (k, col) in enumerate(zip(vtab.columns, [C1, C2, C3, C4], strict=False)):
    ax.bar(xb + (i - 1.5) * w, vtab[k], w, color=col, label=k.replace("\n", " "))
ax.set_xticks(xb, BOARDS)
ax.set_ylim(90, 100.5)
ax.set_ylabel("Bus voltage [% of 415 V]")
ax.legend(fontsize=6.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)
ax.set_title("Board voltages in four load-flow scenarios", fontsize=9)
save(fig, "pp_lf_scenarios")
scen = []
for k, n in cases.items():
    tl = n.res_trafo.loading_percent
    scen.append(
        {
            "scenario": k.replace("\n", " "),
            "P_MW": n.res_ext_grid.p_mw[0],
            "Q_Mvar": n.res_ext_grid.q_mvar[0],
            "losses_kW": (n.res_line.pl_mw.sum() + n.res_trafo.pl_mw.sum()) * 1000,
            "V_min_pct": n.res_bus.vm_pu.min() * 100,
            "TR_PMCC1_loading_pct": tl[0],
            "max_cable_loading_pct": n.res_line.loading_percent.max(),
            "cables_over_100pct": int((n.res_line.loading_percent > 100).sum()),
        }
    )
scen = pd.DataFrame(scen)
scen.to_csv(OUT / "pp_lf_scenarios.csv", index=False)
print(scen.round(2).to_string())

# ------------------------------------------------------------------ 3 equipment loading
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.6]})
tr = net.trafo.assign(loading=net.res_trafo.loading_percent).query("in_service")
ax1.barh(tr.name, tr.loading, color=[C4 if v > 80 else C1 for v in tr.loading])
ax1.axvline(100, color="k", lw=0.8)
for y, v in enumerate(tr.loading):
    ax1.text(v + 1, y, f"{v:.1f} %", va="center", fontsize=7)
ax1.set_xlim(0, 115)
ax1.set_xlabel("Loading [%]")
ax1.set_title("Transformers", fontsize=9)
ld = net.res_line.loading_percent[net.line.in_service].sort_values(ascending=False).values
ax2.bar(np.arange(len(ld)), ld, color=[C4 if v > 80 else (C2 if v > 60 else C1) for v in ld], width=0.9)
ax2.axhline(100, color="k", lw=0.8)
ax2.set_xlabel("Cables, sorted by loading")
ax2.set_ylabel("Loading [% of derated ampacity]")
ax2.set_title(f"Cables ({len(ld)} in service; max {ld.max():.1f} %)", fontsize=9)
fig.suptitle("Equipment loading in normal operation (pandapower)", fontsize=9.5, y=1.02)
save(fig, "pp_loading")

# ------------------------------------------------------------------ 4 short circuit max/min
sc.calc_sc(net, case="max", ip=True, branch_results=False)
smax = net.res_bus_sc.copy()
net_min = make()
sc.calc_sc(net_min, case="min", branch_results=False)
smin = net_min.res_bus_sc.copy()
rows = []
for b in ["SWB-6.6"] + BOARDS:
    i = net.bus.index[net.bus.name == b][0]
    rows.append(
        {
            "board": b,
            "kV": net.bus.vn_kv[i],
            "Ik_max_kA": smax.ikss_ka[i],
            "ip_kA": smax.ip_ka[i],
            "Ik_min_kA": smin.ikss_ka[i],
        }
    )
sct = pd.DataFrame(rows)
sct.to_csv(OUT / "pp_short_circuit.csv", index=False)
fig, ax = plt.subplots(figsize=(7.2, 3.4))
xb = np.arange(len(sct))
ax.bar(xb - 0.27, sct.Ik_max_kA, 0.27, color=C4, label="Ik'' max (c = 1.1)")
ax.bar(xb, sct.Ik_min_kA, 0.27, color=C1, label="Ik'' min (c = 0.95, 80 % source)")
ax.bar(xb + 0.27, sct.ip_kA, 0.27, color=C2, label="peak current ip (max)")
ax.axhline(65, color="k", ls="--", lw=0.9)
ax.text(len(sct) - 0.5, 66, "65 kA board rating (for Ik'' of the 415 V boards)", ha="right", fontsize=7)
for x, v in zip(xb, sct.Ik_max_kA, strict=False):
    ax.text(x - 0.27, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.3, rotation=90)
ax.set_xticks(xb, sct.board)
ax.set_ylabel("Current [kA]")
ax.legend(fontsize=7, frameon=False, loc="upper right")
ax.set_title("Short-circuit currents per board (pandapower, IEC 60909-0)", fontsize=9)
save(fig, "pp_short_circuit")
print(sct.round(2).to_string())

# ------------------------------------------------------------------ 5 motor starting
SQ3 = np.sqrt(3)
dol = F[(F.feeder_type == "DOL") & (F.P_kW >= 15)].sort_values("P_kW", ascending=False)
ms = []
for _, m in dol.iterrows():
    n = make()  # converged normal case, used as start values
    li = n.line.index[n.line.name == m.cable_id][0]
    lb = n.line.to_bus[li]
    for k in n.load.index[n.load.bus == lb]:
        n.load.loc[k, "in_service"] = False
    ist = m.Ist_sheet_A * m.FLC_corrected_A / m.FLC_sheet_A
    s = SQ3 * 0.415 * ist / 1000  # MVA at rated voltage
    pp.create_load(
        n,
        lb,
        p_mw=s * m.pf_start,
        q_mvar=s * np.sin(np.arccos(m.pf_start)),
        const_z_p_percent=100,
        const_z_q_percent=100,
        name="start",
    )
    try:
        pp.runpp(
            n, algorithm="nr", init="flat", max_iteration=300, calculate_voltage_angles=False, numba=False
        )
    except Exception:
        try:
            pp.runpp(
                n, algorithm="iwamoto_nr", max_iteration=100, calculate_voltage_angles=False, numba=False
            )
        except Exception:
            print("no convergence when starting", m.to_tag)
            continue
    fb = n.line.from_bus[li]
    ms.append(
        {
            "motor": m.to_tag,
            "board": m.from_tag,
            "kW": m.P_kW,
            "I_start_A": ist,
            "U_terminal_pct": n.res_bus.vm_pu[lb] * 100,
            "U_board_pct": n.res_bus.vm_pu[fb] * 100,
            "dip_board_pp": (net.res_bus.vm_pu[fb] - n.res_bus.vm_pu[fb]) * 100,
            "vd_start_sheet_pct": m.vd_start_sheet_pct,
        }
    )
ms = pd.DataFrame(ms)
ms.to_csv(OUT / "pp_motor_starting.csv", index=False)
top_ms = ms.head(14).copy()
top_ms["vd_feeder_pp"] = top_ms.U_board_pct - top_ms.U_terminal_pct
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.7, 1]})
xb = np.arange(len(top_ms))
ax.bar(xb - 0.2, top_ms.vd_feeder_pp, 0.4, color=C1, label="pandapower (board voltage as computed)")
ax.bar(xb + 0.2, top_ms.vd_start_sheet_pct, 0.4, color=C2, label="calculation sheet (415 V at board)")
ax.axhline(15, color=C4, ls="--", lw=0.9)
ax.text(len(top_ms) - 0.5, 15.3, "15 % limit", ha="right", fontsize=7, color=C4)
ax.set_xticks(xb, [f"{r.motor} ({r.kW:g} kW)" for r in top_ms.itertuples()], rotation=90, fontsize=6)
ax.set_ylabel("Starting voltage drop in the feeder [%]")
ax.legend(fontsize=6.5, frameon=False, loc="upper right")
ax.set_ylim(0, 19)
ax.set_title("Voltage drop of the motor cable during start", fontsize=8.5)
ax2.bar(xb, top_ms.U_board_pct, color=C3)
ax2.set_ylim(90, 100)
ax2.set_xticks(xb, top_ms.motor, rotation=90, fontsize=5.8)
ax2.set_ylabel("Board voltage during start [%]")
ax2.set_title("Voltage at the supplying board", fontsize=8.5)
fig.suptitle(
    "Motor starting study: DOL motors started one at a time (pandapower, constant-impedance start)",
    fontsize=9,
    y=1.02,
)
save(fig, "pp_motor_starting")
print(top_ms.round(2).to_string())

# ------------------------------------------------------------------ 6 pandapower vs analytic engine
full = make(1.0, False)  # every load at full load, as assumed per feeder in the sheet
cmp_ = []
for _, r in F.iterrows():
    li = full.line.index[full.line.name == r.cable_id][0]
    if not full.line.in_service[li] or r.to_tag in set(F.from_tag) or r.to_tag.startswith("LTR-"):
        continue
    vd_pp = (full.res_bus.vm_pu[full.line.from_bus[li]] - full.res_bus.vm_pu[full.line.to_bus[li]]) * 100
    cmp_.append(
        {
            "cable_id": r.cable_id,
            "type": r.feeder_type,
            "vd_analytic_pct": r.vd_run_corrected_pct,
            "vd_pandapower_pct": vd_pp,
        }
    )
cmp_ = pd.DataFrame(cmp_)
cmp_["diff_pp"] = cmp_.vd_pandapower_pct - cmp_.vd_analytic_pct
cmp_.to_csv(OUT / "pp_vs_analytic.csv", index=False)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
for t, col in zip(["DOL", "VFD", "POWER"], [C1, C2, C3], strict=False):
    d = cmp_[cmp_.type == t]
    ax1.scatter(d.vd_analytic_pct, d.vd_pandapower_pct, s=12, color=col, label=t, alpha=0.85)
mx = cmp_[["vd_analytic_pct", "vd_pandapower_pct"]].max().max() * 1.05
ax1.plot([0, mx], [0, mx], color="k", lw=0.7)
ax1.set_xlabel("Analytic engine (IEC formula) [%]")
ax1.set_ylabel("pandapower load flow [%]")
ax1.set_title("Running voltage drop per feeder", fontsize=9)
ax1.legend(fontsize=7, frameon=False)
ax2.hist(cmp_.diff_pp, bins=25, color=C1)
ax2.set_xlabel("pandapower minus analytic [percentage points]")
ax2.set_ylabel("Feeders")
ax2.set_title(
    f"Difference (mean {cmp_.diff_pp.mean():+.3f}, max {cmp_.diff_pp.abs().max():.3f} pp)", fontsize=9
)
save(fig, "pp_vs_analytic")
print(
    "compare n",
    len(cmp_),
    "mean diff",
    round(cmp_.diff_pp.mean(), 4),
    "max abs",
    round(cmp_.diff_pp.abs().max(), 4),
    "r",
    round(np.corrcoef(cmp_.vd_analytic_pct, cmp_.vd_pandapower_pct)[0, 1], 5),
)

# ------------------------------------------------------------------ 7 result reports
bus_rep = pd.DataFrame(
    {
        "bus": net.bus.name,
        "kV": net.bus.vn_kv,
        "U_pct": net.res_bus.vm_pu * 100,
        "P_load_kW": net.res_bus.p_mw * 1000,
        "Q_load_kvar": net.res_bus.q_mvar * 1000,
        "Ik_max_kA": smax.ikss_ka,
        "ip_kA": smax.ip_ka,
    }
)
br = net.res_line.join(net.line[["name", "length_km", "parallel", "in_service"]])
br_rep = pd.DataFrame(
    {
        "cable": br.name,
        "from": net.bus.name[net.line.from_bus].values,
        "to": net.bus.name[net.line.to_bus].values,
        "runs": br.parallel,
        "length_m": br.length_km * 1000,
        "P_kW": br.p_from_mw * 1000,
        "Q_kvar": br.q_from_mvar * 1000,
        "I_A": br.i_ka * 1000,
        "loading_pct": br.loading_percent,
        "losses_kW": br.pl_mw * 1000,
        "status": np.where(br.in_service, "in service", "open"),
    }
)
tr_rep = pd.DataFrame(
    {
        "transformer": net.trafo.name,
        "MVA": net.trafo.sn_mva,
        "P_hv_kW": net.res_trafo.p_hv_mw * 1000,
        "Q_hv_kvar": net.res_trafo.q_hv_mvar * 1000,
        "I_hv_A": net.res_trafo.i_hv_ka * 1000,
        "I_lv_A": net.res_trafo.i_lv_ka * 1000,
        "loading_pct": net.res_trafo.loading_percent,
        "losses_kW": net.res_trafo.pl_mw * 1000,
    }
)
for n_, d in [("report_bus", bus_rep), ("report_branch", br_rep), ("report_transformer", tr_rep)]:
    d.to_csv(OUT / f"{n_}.csv", index=False)


def table_pages(pdf, title, df, rows_per_page=52):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:,.2f}")
    for p0 in range(0, len(df), rows_per_page):
        part = df.iloc[p0 : p0 + rows_per_page]
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.05, 0.04, 0.9, 0.9])
        ax.axis("off")
        fig.text(
            0.05, 0.965, f"{title}  ({p0 + 1}-{p0 + len(part)} of {len(df)})", fontsize=11, weight="bold"
        )
        fig.text(
            0.05,
            0.948,
            "pandapower load flow and IEC 60909 short circuit; normal operation "
            "(conventional design, diversity 0.8, standby loads off)",
            fontsize=7.5,
            color="0.35",
        )
        t = ax.table(
            cellText=part.values,
            colLabels=list(part.columns),
            loc="upper center",
            cellLoc="right",
            colLoc="center",
        )
        t.auto_set_font_size(False)
        t.set_fontsize(6.3)
        t.scale(1, 1.08)
        for (r, _c), cell in t.get_celld().items():
            cell.set_linewidth(0.3)
            if r == 0:
                cell.set_facecolor("#dde6ee")
                cell.set_text_props(weight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#f5f5f5")
        pdf.savefig(fig)
        plt.close(fig)


with PdfPages(OUT / "pp_reports.pdf") as pdf:
    table_pages(pdf, "Transformer report", tr_rep)
    table_pages(pdf, "Bus report", bus_rep)
    table_pages(pdf, "Branch (cable) report", br_rep)
    table_pages(pdf, "Load-flow scenarios", scen)
    table_pages(pdf, "Short-circuit report (boards)", sct)
    table_pages(pdf, "Motor starting report", ms)
print("saved pp_reports.pdf")

# ------------------------------------------------------------------ 8 interactive plotly
g = top.create_nxgraph(net, include_out_of_service=False)
tree = nx.bfs_tree(g.subgraph(nx.node_connected_component(g, 0)), 0)
pos, nxt = {}, [0.0]


def place(nd, d):
    kids = sorted(tree.successors(nd), key=lambda k: (tree.out_degree(k) == 0, k))
    if not kids:
        pos[nd] = (nxt[0], -d)
        nxt[0] += 1
        return
    for i, k in enumerate(kids):
        if i and (tree.out_degree(k) or tree.out_degree(kids[i - 1])):
            nxt[0] += 3
        place(k, d + 1)
    pos[nd] = (sum(pos[k][0] for k in kids) / len(kids), -d)


place(0, 0)
net.bus["geo"] = [
    json.dumps({"type": "Point", "coordinates": [pos.get(b, (0, 0))[0], pos.get(b, (0, 0))[1] * 8]})
    for b in net.bus.index
]
net.line["geo"] = None
try:
    from pandapower.plotting.plotly import pf_res_plotly

    pf_res_plotly(
        net,
        filename=str(OUT / "pp_network_interactive.html"),
        auto_open=False,
        climits_volt=(0.88, 1.0),
        climits_load=(0, 100),
    )
    print("saved pp_network_interactive.html")
except Exception as e:  # plotly output is optional
    print("plotly skipped:", e)
