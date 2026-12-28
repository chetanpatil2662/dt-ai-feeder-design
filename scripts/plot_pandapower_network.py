"""Network diagram of the 415 V case network drawn with pandapower.plotting.

(a) load flow: bus voltage and cable loading, (b) IEC 60909 maximum I_k'' per bus.
Conventional design, diversity 0.8, standby loads off (as in Figure 10 of the thesis).
Run:  .venv/bin/python scripts/plot_pandapower_network.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandapower as pp
import pandapower.plotting as plot
import pandapower.shortcircuit as sc
import pandapower.topology as top

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library, load_loads  # noqa: E402
from dt.network import build_network, cable_choice_from, standby_from_load_list  # noqa: E402
from dt.sizing import size_all  # noqa: E402

OUT = ROOT / "thesis" / "figures"
BOARDS = ["SWB-6.6", "PMCC-1", "EPMCC-1", "PMCC-3", "MCC-1", "ASB-1", "LDB-1", "ELDB-1"]

a = Assumptions()
f, lib = load_feeders(), load_library()
net = build_network(
    f, cable_choice_from(size_all(f, lib, a), lib, "design"), a, 0.8, standby_from_load_list(load_loads())
)
pp.runpp(net, algorithm="nr", init="flat", calculate_voltage_angles=False, numba=False)
vm = net.res_bus.vm_pu.copy()
loading = net.res_line.loading_percent.copy()
sc.calc_sc(net, case="max", ip=False, ith=False, branch_results=False)
ik = net.res_bus_sc.ikss_ka.copy()

# --- tree layout: energised buses only, x by leaf order, y by depth ---------------
g = top.create_nxgraph(net, include_out_of_service=False)
live = [b for b in nx.node_connected_component(g, 0)]
tree = nx.bfs_tree(g.subgraph(live), 0)
pos, nxt = {}, [0.0]


def place(n, d):
    kids = sorted(tree.successors(n), key=lambda k: (tree.out_degree(k) == 0, k))
    if not kids:
        pos[n] = (nxt[0], -d)
        nxt[0] += 1
        return
    for i, k in enumerate(kids):
        if i and (tree.out_degree(k) or tree.out_degree(kids[i - 1])):
            nxt[0] += 6 if d == 0 else 1.2  # gap between sub-boards
        place(k, d + 1)
    pos[n] = (sum(pos[k][0] for k in kids) / len(kids), -d)


place(0, 0)
kids0 = sorted(pos[k][0] for k in tree.successors(0))
pos[0] = ((kids0[0] + kids0[1]) / 2, 0.6)  # source between PMCC-1 and EPMCC-1, raised
xs = max(p[0] for p in pos.values()) or 1
pos = {b: (x / xs * 30, y * 3.2) for b, (x, y) in pos.items()}
net.bus["geo"] = [
    json.dumps({"type": "Point", "coordinates": list(pos.get(b, (0.0, 0.0)))}) for b in net.bus.index
]
lines = net.line.index[net.line.in_service & net.line.from_bus.isin(pos) & net.line.to_bus.isin(pos)]
trafos = net.trafo.index[net.trafo.in_service & net.trafo.hv_bus.isin(pos) & net.trafo.lv_bus.isin(pos)]
buses = [b for b in net.bus.index if b in pos]
net.res_bus["vm_pu"] = vm
net.res_line["loading_percent"] = loading


def labels(ax, value):
    for name in BOARDS:
        b = net.bus.index[net.bus.name == name]
        if len(b) and b[0] in pos:
            x, y = pos[b[0]]
            dx = {"EPMCC-1": -16, "PMCC-3": 16, "PMCC-1": -26, "SWB-6.6": -30}.get(name, 0)
            ax.annotate(
                f"{name}\n{value(b[0])}",
                (x, y),
                xytext=(dx, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.5),
            )


plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, axes = plt.subplots(2, 1, figsize=(7.2, 9.6))

# (a) load flow
ax = axes[0]
lc = plot.create_line_collection(
    net,
    lines=lines,
    use_bus_geodata=True,
    cmap="YlOrRd",
    norm=plt.Normalize(0, 100),
    z=loading.loc[lines],
    linewidths=1.4,
)
bc = plot.create_bus_collection(
    net, buses=buses, size=0.28, cmap="viridis_r", norm=plt.Normalize(0.88, 1.0), z=vm.loc[buses], zorder=3
)
tc = plot.create_trafo_collection(net, trafos=trafos, size=0.45, color="0.25", linewidths=0.8)
plot.draw_collections([lc, bc, tc], ax=ax, plot_colorbars=False)
fig.colorbar(bc, cax=ax.inset_axes([0.02, -0.06, 0.44, 0.025]), orientation="horizontal").set_label(
    "bus voltage [p.u.]"
)
fig.colorbar(lc, cax=ax.inset_axes([0.54, -0.06, 0.44, 0.025]), orientation="horizontal").set_label(
    "cable loading [%]"
)
labels(ax, lambda b: f"{vm.at[b] * 100:.1f} %")
ax.set_title("(a) Load flow: bus voltage and cable loading", fontsize=9)

# (b) short circuit
ax = axes[1]
lc2 = plot.create_line_collection(net, lines=lines, use_bus_geodata=True, color="0.65", linewidths=0.9)
bc2 = plot.create_bus_collection(
    net, buses=buses, size=0.28, cmap="plasma", norm=plt.Normalize(0, 55), z=ik.loc[buses], zorder=3
)
tc2 = plot.create_trafo_collection(net, trafos=trafos, size=0.45, color="0.25", linewidths=0.8)
plot.draw_collections([lc2, bc2, tc2], ax=ax, plot_colorbars=False)
fig.colorbar(bc2, cax=ax.inset_axes([0.28, -0.06, 0.44, 0.025]), orientation="horizontal").set_label(
    r"$I_k''$ [kA]"
)
labels(ax, lambda b: f"{ik.at[b]:.1f} kA")
ax.set_title(r"(b) Short circuit (IEC 60909, maximum): initial current $I_k''$ per bus", fontsize=9)

for ax in axes:
    ax.set_aspect("auto")
    ax.margins(x=0.03, y=0.12)
fig.subplots_adjust(hspace=0.32)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig_pp_network.{ext}", dpi=200, bbox_inches="tight")

print(f"buses drawn {len(buses)}, lines {len(lines)}, trafos {len(trafos)}")
print(
    f"V min {vm.loc[buses].min():.3f} pu, max loading {loading.loc[lines].max():.1f} %, "
    f"Ik'' {ik.loc[buses].min():.1f}-{ik.loc[buses].max():.1f} kA"
)
