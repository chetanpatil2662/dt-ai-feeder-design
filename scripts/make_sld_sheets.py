"""ETAP-style single-line diagram sheets of the 415 V case network, computed with pandapower.

Load flow (LF) sheets: branch flow kVA / A / PF (green), bus voltage in % (green),
cable ID, size and length (blue). Short-circuit (SC) sheets: IEC 60909 maximum I_k'' and i_p
at every bus (red), compared with the 65 kA board rating.
Operating case as in the thesis: conventional design, diversity 0.8, standby loads off.

Run:  .venv/bin/python scripts/make_sld_sheets.py
Output: thesis/figures/sld/sld_lf.pdf, sld_sc.pdf (A3 landscape, one sheet per page) + PNG previews
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandapower as pp
import pandapower.shortcircuit as sc
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library, load_loads  # noqa: E402
from dt.network import STANDBY_INCOMERS, build_network, cable_choice_from, standby_from_load_list  # noqa: E402
from dt.sizing import size_all  # noqa: E402

OUT = ROOT / "thesis" / "figures" / "sld"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 16.54, 11.69  # A3 landscape, inches
GREEN, BLUE, RED, GREY = "#1a7f1a", "#1f3fbf", "#c0262d", "#8a8a8a"
FS = 5.2  # base font size (pt)
BOARD_RATING_KA = 65.0

# ---------------------------------------------------------------- network + results
a = Assumptions()
F = load_feeders()
lib = load_library()
net = build_network(
    F, cable_choice_from(size_all(F, lib, a), lib, "design"), a, 0.8, standby_from_load_list(load_loads())
)
pp.runpp(net, algorithm="nr", init="flat", calculate_voltage_angles=False, numba=False)
VM = net.res_bus.vm_pu.copy()
RL = net.res_line.copy()
RT = net.res_trafo.copy()
REG = net.res_ext_grid.copy()
sc.calc_sc(net, case="max", ip=True, ith=False, branch_results=False)
IK = net.res_bus_sc.ikss_ka.copy()
IP = net.res_bus_sc.ip_ka.copy()

LINE = {n: i for i, n in net.line.name.items()}
BUS = dict(net["bus_of"])
SEC = dict(net["ltr_secondary"])
TRAFO = {n: i for i, n in net.trafo.name.items()}
BOARDS = set(F.from_tag)
CHILDREN = {b: F[F.from_tag == b].reset_index(drop=True) for b in BOARDS}
SHEET_OF = {"PMCC-1": 2, "MCC-1": 3, "EPMCC-1": 4, "ASB-1": 4, "LDB-1": 5, "ELDB-1": 5}


def bus_of(tag):
    return SEC.get(tag, BUS.get(tag))


def size_text(r):
    cond = "Cu" if str(r.conductor).upper().startswith("CU") else "Al"
    cores = "3.5C" if r.cores == 3.5 else f"{int(r.cores)}C"
    return f"{int(r.runs)}-{cores} {r.size_mm2:g} {cond}"


def flow(li):
    """kVA, A, PF (%) at the sending end of a line."""
    p, q = RL.at[li, "p_from_mw"], RL.at[li, "q_from_mvar"]
    s = np.hypot(p, q) * 1000
    pf = abs(p) * 1000 / s * 100 if s > 1e-6 else float("nan")
    return s, RL.at[li, "i_ka"] * 1000, pf


# ---------------------------------------------------------------- drawing primitives
def txt(ax, x, y, s, c="k", fs=FS, **kw):
    ax.text(x, y, s, color=c, fontsize=fs, family="DejaVu Sans", **kw)


def busbar(ax, x1, x2, y, lw=3.2):
    ax.plot([x1, x2], [y, y], color="k", lw=lw, solid_capstyle="butt", zorder=3)


def vline(ax, x, y1, y2, dashed=False, c="k"):
    ax.plot([x, x], [y1, y2], color=c, lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=2)


def breaker(ax, x, y, open_=False):
    ax.add_patch(Rectangle((x - 0.035, y - 0.05), 0.07, 0.1, fc="white", ec="k", lw=0.6, zorder=4))
    if open_:
        txt(ax, x + 0.06, y - 0.03, "Open", RED, FS - 0.5)


def cable(ax, x, y):
    ax.add_patch(Rectangle((x - 0.03, y - 0.13), 0.06, 0.26, fc="white", ec="k", lw=0.6, zorder=4))


def motor(ax, x, y, r=0.11):
    ax.add_patch(Circle((x, y - r), r, fc="white", ec="k", lw=0.7, zorder=4))
    txt(ax, x, y - r, "M", fs=FS, ha="center", va="center", zorder=5)
    return y - 2 * r


def static_load(ax, x, y):
    ax.add_patch(Polygon([[x - 0.07, y], [x + 0.07, y], [x, y - 0.14]], closed=True, fc="k", zorder=4))
    return y - 0.14


def transformer(ax, x, y, r=0.1):
    ax.add_patch(Circle((x, y - r), r, fc="none", ec="k", lw=0.7, zorder=4))
    ax.add_patch(Circle((x, y - 2.6 * r), r, fc="none", ec="k", lw=0.7, zorder=4))
    return y - 3.6 * r


def vfd(ax, x, y):
    ax.add_patch(Rectangle((x - 0.09, y - 0.2), 0.18, 0.2, fc="white", ec="k", lw=0.7, zorder=4))
    ax.plot([x - 0.09, x + 0.09], [y - 0.2, y], color="k", lw=0.5, zorder=5)
    txt(ax, x - 0.065, y - 0.06, "~", fs=FS - 1, zorder=5)
    txt(ax, x + 0.02, y - 0.18, "=", fs=FS - 1, zorder=5)
    return y - 0.2


def grid(ax, x, y, s=0.28):
    ax.add_patch(Rectangle((x - s / 2, y), s, s, fc="white", ec="k", lw=1.0, zorder=4))
    for k in np.linspace(-s / 2, s / 2, 5):
        ax.plot([x + k, x + min(s / 2, k + s)], [y, y + min(s, s / 2 - k)], color="k", lw=0.4, zorder=5)
        ax.plot([x + k, x + max(-s / 2, k - s)], [y, y + min(s, k + s / 2)], color="k", lw=0.4, zorder=5)


def bus_value(ax, x, y, b, mode, angle=22):
    if b is None or np.isnan(VM.get(b, np.nan)):
        return
    if mode == "lf":
        txt(ax, x, y + 0.02, f"{VM[b] * 100:.2f} %", GREEN, FS, rotation=angle, ha="left", va="bottom")
    else:
        txt(ax, x, y + 0.02, f"{IK[b]:.2f} kA", RED, FS, rotation=angle, ha="left", va="bottom")


# ---------------------------------------------------------------- one outgoing feeder
def feeder(ax, r, x, y0, mode, w):
    """Draw feeder r leaving a bus at height y0, drop line at x. Returns lowest y used."""
    li = LINE[r.cable_id]
    live = bool(net.line.at[li, "in_service"])
    standby = r.cable_id in STANDBY_INCOMERS or not live
    tx = x + 0.06
    vline(ax, x, y0, y0 - 1.62, dashed=standby)
    if mode == "lf" and live:
        s, i, pf = flow(li)
        if s < 0.05:
            txt(ax, tx, y0 - 0.08, "0 kVA\n(standby)", GREY, FS - 0.4, va="top", linespacing=1.15)
        else:
            txt(
                ax,
                tx,
                y0 - 0.08,
                f"{s:,.1f} kVA\n{i:,.1f} A\n{pf:.2f}% PF",
                GREEN,
                FS - 0.4,
                va="top",
                linespacing=1.15,
            )
    breaker(ax, x, y0 - 0.62, open_=standby)
    cable(ax, x, y0 - 1.0)
    txt(ax, tx, y0 - 0.86, r.cable_id, BLUE, FS - 0.2, va="top", weight="bold")
    txt(
        ax,
        tx,
        y0 - 0.99,
        f"{size_text(r)}\n{r.length_with_margin_m:g} m",
        BLUE,
        FS - 0.6,
        va="top",
        linespacing=1.1,
    )
    if mode == "lf" and live:
        load_pct = RL.at[li, "loading_percent"]
        txt(ax, tx, y0 - 1.3, f"{load_pct:.1f} % load", GREEN if load_pct < 80 else RED, FS - 0.8, va="top")
    yb = y0 - 1.62
    tag = r.to_tag
    b = net.line.at[li, "to_bus"]
    sub = tag in BOARDS and tag not in ("LTR-1A", "LTR-1B", "LTR-2") and not tag.startswith("VFD-")
    if sub:  # incomer of a downstream board: arrow + sheet reference
        ax.annotate("", (x, yb - 0.32), (x, yb), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
        txt(ax, x, yb - 0.36, tag, BLUE, FS, ha="center", va="top", weight="bold")
        txt(ax, x, yb - 0.5, f"(Sheet {SHEET_OF.get(tag, '-')})", GREY, FS - 0.8, ha="center", va="top")
        if not standby:
            bus_value(ax, x + 0.05, yb - 0.28, b, mode)
        return yb - 0.62
    # end bus of the feeder
    busbar(ax, x - 0.13, x + 0.13, yb, lw=2.2)
    if not standby or mode == "sc":
        bus_value(ax, x + 0.15, yb - 0.02, b, mode)
    y = yb
    if tag.startswith("VFD-"):  # VFD panel: drive + motor cable + motor
        m = CHILDREN[tag].iloc[0]
        vline(ax, x, y, y - 0.12)
        y = vfd(ax, x, y - 0.12)
        txt(ax, x + 0.12, y + 0.12, tag, BLUE, FS - 0.6, va="top")
        mli = LINE[m.cable_id]
        vline(ax, x, y, y - 0.7)
        cable(ax, x, y - 0.33)
        txt(
            ax,
            tx,
            y - 0.2,
            f"{m.cable_id}\n{size_text(m)}\n{m.length_with_margin_m:g} m",
            BLUE,
            FS - 0.6,
            va="top",
            linespacing=1.1,
        )
        if mode == "lf":
            s, i, pf = flow(mli)
            txt(ax, x - 0.06, y - 0.05, f"{i:.1f} A", GREEN, FS - 0.8, ha="right", va="top")
        y = motor(ax, x, y - 0.7)
        bus_value(ax, x + 0.13, y + 0.08, net.line.at[mli, "to_bus"], mode)
        txt(
            ax,
            x,
            y - 0.04,
            f"{m.to_tag}\n{round(m.P_kW, 1):g} kW",
            BLUE,
            FS - 0.4,
            ha="center",
            va="top",
            linespacing=1.1,
        )
        return y - 0.3
    if tag in ("LTR-1A", "LTR-1B", "LTR-2"):  # lighting transformer + outgoing cable(s)
        ti = TRAFO[tag]
        vline(ax, x, y, y - 0.1)
        y = transformer(ax, x, y - 0.1)
        on = bool(net.trafo.at[ti, "in_service"]) and not standby
        txt(
            ax,
            x - 0.12,
            y + 0.36,
            f"{tag}\n{net.trafo.at[ti, 'sn_mva'] * 1000:g} kVA\n{net.trafo.at[ti, 'vk_percent']:g} %Z",
            BLUE,
            FS - 0.7,
            va="top",
            ha="right",
            linespacing=1.1,
        )
        if mode == "lf" and on:
            txt(ax, x - 0.12, y + 0.02, f"{RT.at[ti, 'loading_percent']:.1f} %", GREEN, FS - 0.5, ha="right")
        busbar(ax, x - 0.13, x + 0.13, y - 0.08, lw=2.2)
        if on:
            bus_value(ax, x + 0.15, y - 0.1, SEC.get(tag), mode, angle=0)
        y -= 0.08
        kids = CHILDREN[tag]
        kids = kids[kids.cable_id.isin(STANDBY_INCOMERS) == standby]  # matching normal / standby path
        for _, k in kids.iterrows():
            kli = LINE[k.cable_id]
            kon = bool(net.line.at[kli, "in_service"]) and k.cable_id not in STANDBY_INCOMERS
            vline(ax, x, y, y - 0.55, dashed=not kon)
            cable(ax, x, y - 0.28)
            txt(
                ax,
                tx,
                y - 0.14,
                f"{k.cable_id}\n{size_text(k)}\n{k.length_with_margin_m:g} m",
                BLUE,
                FS - 0.6,
                va="top",
                linespacing=1.1,
            )
            if mode == "lf" and kon:
                s, i, pf = flow(kli)
                txt(ax, x - 0.06, y - 0.05, f"{s:,.0f} kVA\n{i:.0f} A", GREEN, FS - 0.8, ha="right", va="top")
            ax.annotate("", (x, y - 0.8), (x, y - 0.55), arrowprops=dict(arrowstyle="-|>", lw=0.8))
            txt(
                ax,
                x,
                y - 0.83,
                f"{k.to_tag} (Sheet {SHEET_OF.get(k.to_tag, '-')})",
                BLUE,
                FS - 0.4,
                ha="center",
                va="top",
            )
            break  # one outgoing cable shown (the duplicate supply is on the board's own sheet)
        return y - 1.0
    # ordinary load
    vline(ax, x, yb, yb - 0.12)
    if r.feeder_type == "DOL":
        y = motor(ax, x, yb - 0.12)
    else:
        y = static_load(ax, x, yb - 0.12)
    txt(
        ax,
        x,
        y - 0.04,
        f"{tag}\n{round(r.P_kW, 1):g} kW",
        BLUE,
        FS - 0.4,
        ha="center",
        va="top",
        linespacing=1.1,
    )
    if mode == "lf" and standby is False and RL.at[li, "p_from_mw"] < 1e-6:
        txt(ax, x, y - 0.3, "standby", GREY, FS - 0.8, ha="center", va="top")
    return y - 0.3


# ---------------------------------------------------------------- one board band
def board(ax, tag, rows, x0, x1, y0, mode, incomer=None):
    n = len(rows)
    w = (x1 - x0) / n
    busbar(ax, x0, x1, y0)
    b = bus_of(tag)
    txt(ax, x0, y0 + 0.07, f"{tag}", BLUE, FS + 1.2, weight="bold", va="bottom")
    txt(ax, x0, y0 + 0.24, "0.415 kV", BLUE, FS, va="bottom")
    if mode == "lf":
        txt(ax, x1, y0 + 0.07, f"{VM[b] * 100:.2f} %", GREEN, FS + 1.5, ha="right", va="bottom", rotation=15)
    else:
        col = RED if IK[b] > BOARD_RATING_KA else GREEN
        txt(
            ax,
            x1,
            y0 + 0.07,
            f"Ik'' = {IK[b]:.2f} kA   ip = {IP[b]:.1f} kA   (rating {BOARD_RATING_KA:g} kA)",
            col if IK[b] > BOARD_RATING_KA else RED,
            FS + 1.2,
            ha="right",
            va="bottom",
        )
    if incomer:  # supply arrow on the bus from the upstream board
        xi = x0 + 0.95
        ax.annotate("", (xi, y0), (xi, y0 + 0.5), arrowprops=dict(arrowstyle="-|>", lw=0.9))
        txt(ax, xi + 0.06, y0 + 0.5, incomer, GREY, FS - 0.2, va="top")
    low = y0
    for i, (_, r) in enumerate(rows.iterrows()):
        x = x0 + (i + 0.22) * w
        low = min(low, feeder(ax, r, x, y0, mode, w))
    return low


def sheet(title, no, mode):
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(Rectangle((0.25, 0.25), W - 0.5, H - 0.5, fc="none", ec="k", lw=1.0))
    study = "LF Normal" if mode == "lf" else "Short Circuit (IEC 60909, max)"
    # title block (the top strip is left free for the thesis caption)
    ax.add_patch(Rectangle((W - 5.35, 0.25), 5.1, 1.32, fc="none", ec="k", lw=0.8))
    note = (
        "Load flow: pandapower Newton-Raphson; conventional design; diversity 0.8; standby loads off.\n"
        "Green: branch flow kVA / A / PF and bus voltage in % of 415 V.  Blue: equipment and cables."
        if mode == "lf"
        else "Short circuit: pandapower IEC 60909-0, maximum, c = 1.1, motor contribution not included.\n"
        "Red: initial symmetrical current Ik'' at each bus; ip = peak current."
    )
    txt(ax, W - 5.25, 1.5, f"{study} SLD  -  Sheet {no} of 5", "k", FS + 3.5, va="top", weight="bold")
    txt(ax, W - 5.25, 1.24, f"{title}", "k", FS + 2.5, va="top")
    txt(ax, W - 5.25, 1.02, "Industrial plant, 415 V network (anonymised)", "k", FS + 1.5, va="top")
    txt(ax, W - 5.25, 0.8, note, "k", FS - 0.3, va="top", linespacing=1.3)
    txt(
        ax,
        W - 5.25,
        0.42,
        f"Own illustration; computed with pandapower {pp.__version__}",
        GREY,
        FS - 0.3,
        va="top",
    )
    return fig, ax


def overview(mode):
    fig, ax = sheet("6.6 kV supply, transformers and 415 V main boards", 1, mode)
    xs = W / 2 - 1.2
    eg = net.ext_grid.iloc[0]
    grid(ax, xs, 9.75)
    txt(
        ax,
        xs + 0.25,
        10.0,
        f"6.6 kV source\nSC max {eg.s_sc_max_mva:g} MVAsc\nSC min {eg.s_sc_min_mva:g} MVAsc",
        BLUE,
        FS + 1,
        va="center",
        linespacing=1.2,
    )
    vline(ax, xs, 9.75, 9.0)
    if mode == "lf":
        p, q = REG.at[0, "p_mw"], REG.at[0, "q_mvar"]
        s = np.hypot(p, q) * 1000
        i = s / (np.sqrt(3) * 6.6)
        txt(
            ax,
            xs + 0.07,
            9.5,
            f"{s:,.0f} kVA\n{i:,.1f} A\n{p * 1000 / s * 100:.2f}% PF",
            GREEN,
            FS + 0.6,
            va="top",
            linespacing=1.2,
        )
    busbar(ax, 2.0, W - 2.0, 9.0, lw=4)
    txt(ax, 2.0, 9.08, "SWB-6.6   6.6 kV", BLUE, FS + 2.5, weight="bold", va="bottom")
    if mode == "lf":
        txt(ax, W - 2.0, 9.08, f"{VM[0] * 100:.2f} %", GREEN, FS + 2.5, ha="right", va="bottom", rotation=15)
    else:
        txt(
            ax,
            W - 2.0,
            9.08,
            f"Ik'' = {IK[0]:.2f} kA   ip = {IP[0]:.1f} kA",
            RED,
            FS + 2.5,
            ha="right",
            va="bottom",
        )
    boards = ["PMCC-1", "EPMCC-1", "PMCC-3"]
    xt = [3.3, 8.3, 13.0]
    for tag, x in zip(boards, xt, strict=False):
        ti = TRAFO[f"TR {tag}"]
        tr = net.trafo.loc[ti]
        vline(ax, x, 9.0, 8.4)
        breaker(ax, x, 8.75)
        if mode == "lf":
            p, q, ihv = RT.at[ti, "p_hv_mw"], RT.at[ti, "q_hv_mvar"], RT.at[ti, "i_hv_ka"]
            s = np.hypot(p, q) * 1000
            txt(
                ax,
                x + 0.08,
                8.95,
                f"{s:,.1f} kVA\n{ihv * 1000:,.1f} A\n{p * 1000 / s * 100:.2f}% PF",
                GREEN,
                FS + 0.4,
                va="top",
                linespacing=1.15,
            )
        y = transformer(ax, x, 8.4, r=0.2)
        txt(
            ax,
            x + 0.3,
            8.25,
            f"TR {tag}\n{tr.sn_mva * 1000:g} kVA*\n6.6/0.415 kV\n{tr.vk_percent:g} %Z*",
            BLUE,
            FS + 0.6,
            va="top",
            linespacing=1.2,
        )
        if mode == "lf":
            ld = RT.at[ti, "loading_percent"]
            txt(
                ax,
                x - 0.3,
                8.0,
                f"{ld:.1f} %\nloading",
                RED if ld > 80 else GREEN,
                FS + 0.8,
                ha="right",
                va="center",
                linespacing=1.1,
            )
        vline(ax, x, y, 6.9)
        breaker(ax, x, 7.2)
        if mode == "lf":
            pl, ql, ilv = RT.at[ti, "p_lv_mw"], RT.at[ti, "q_lv_mvar"], RT.at[ti, "i_lv_ka"]
            s = np.hypot(pl, ql) * 1000
            txt(
                ax,
                x + 0.08,
                7.55,
                f"{s:,.1f} kVA\n{ilv * 1000:,.1f} A",
                GREEN,
                FS + 0.4,
                va="top",
                linespacing=1.15,
            )
        b = BUS[tag]
        busbar(ax, x - 1.4, x + 1.4, 6.9, lw=3.5)
        txt(ax, x - 1.4, 6.98, f"{tag}  0.415 kV", BLUE, FS + 2, weight="bold", va="bottom")
        if mode == "lf":
            txt(
                ax, x + 1.4, 6.98, f"{VM[b] * 100:.2f} %", GREEN, FS + 2, ha="right", va="bottom", rotation=15
            )
        else:
            txt(
                ax,
                x + 1.4,
                6.98,
                f"Ik'' {IK[b]:.2f} kA\nip {IP[b]:.1f} kA",
                RED,
                FS + 1.5,
                ha="right",
                va="bottom",
                linespacing=1.1,
            )
        n = len(CHILDREN[tag])
        if tag == "PMCC-3":
            feeder(ax, CHILDREN[tag].iloc[0], x, 6.9, mode, 1.0)
        else:
            ax.annotate("", (x, 6.2), (x, 6.9), arrowprops=dict(arrowstyle="-|>", lw=1.0))
            txt(
                ax,
                x,
                6.12,
                f"{n} outgoing feeders\n(Sheet {SHEET_OF[tag]})",
                GREY,
                FS + 1,
                ha="center",
                va="top",
                linespacing=1.2,
            )
    txt(ax, 0.5, 0.75, "* assumed, not in the case data", GREY, FS + 0.5)
    # summary box
    if mode == "lf":
        lines = [
            "Summary of the load flow",
            f"Source: {REG.at[0, 'p_mw']:.3f} MW, {REG.at[0, 'q_mvar']:.3f} Mvar",
            f"Cable losses: {RL.pl_mw.sum() * 1000:.0f} kW   Transformer losses: {RT.pl_mw.sum() * 1000:.0f} kW",
            f"Lowest bus voltage: {VM.min() * 100:.2f} % ({net.bus.name[VM.idxmin()]})",
            f"Highest cable loading: {RL.loading_percent.max():.1f} % ({net.line.name[RL.loading_percent.idxmax()]})",
        ]
    else:
        lv = net.bus.vn_kv < 1
        lines = [
            "Summary of the short-circuit calculation",
            f"Highest Ik'' at 415 V: {IK[lv].max():.2f} kA ({net.bus.name[IK[lv].idxmax()]})",
            f"Highest ip at 415 V: {IP[lv].max():.1f} kA",
            f"Board rating used in the sheet: {BOARD_RATING_KA:g} kA",
            f"Buses above the rating: {(IK[lv] > BOARD_RATING_KA).sum()}",
        ]
    ax.add_patch(Rectangle((0.5, 1.45), 6.2, 1.35, fc="#f6f6f6", ec="k", lw=0.6))
    for k, s in enumerate(lines):
        txt(
            ax,
            0.62,
            2.62 - k * 0.24,
            s,
            "k",
            FS + 2 + (1 if k == 0 else 0),
            va="top",
            weight="bold" if k == 0 else "normal",
        )
    return fig


def band_sheet(no, title, bands, mode):
    fig, ax = sheet(title, no, mode)
    for tag, rows, x0, x1, y0, inc in bands:
        board(ax, tag, rows, x0, x1, y0, mode, inc)
    return fig


def incomer_text(tag):
    rows = F[(F.to_tag == tag)]
    live = [r for _, r in rows.iterrows() if r.cable_id not in STANDBY_INCOMERS]
    return "from " + ", ".join(f"{r.from_tag} via {r.cable_id}" for r in live)


def sheets(mode):
    mcc = CHILDREN["MCC-1"]
    h = len(mcc) // 2
    figs = [
        overview(mode),
        band_sheet(
            2,
            "PMCC-1 outgoing feeders",
            [("PMCC-1", CHILDREN["PMCC-1"], 0.6, W - 0.6, 9.9, "from TR PMCC-1 (Sheet 1)")],
            mode,
        ),
        band_sheet(
            3,
            "MCC-1 outgoing feeders",
            [
                ("MCC-1", mcc.iloc[:h], 0.6, W - 0.6, 10.0, incomer_text("MCC-1") + " (Sheet 2)"),
                ("MCC-1", mcc.iloc[h:], 0.6, W - 0.6, 5.4, "continued"),
            ],
            mode,
        ),
        band_sheet(
            4,
            "EPMCC-1 and ASB-1 outgoing feeders",
            [
                ("EPMCC-1", CHILDREN["EPMCC-1"], 0.6, W - 0.6, 9.9, "from TR EPMCC-1 (Sheet 1)"),
                ("ASB-1", CHILDREN["ASB-1"], 0.6, 9.5, 5.4, incomer_text("ASB-1") + " (Sheet 2)"),
            ],
            mode,
        ),
        band_sheet(
            5,
            "Lighting boards LDB-1 and ELDB-1",
            [
                ("LDB-1", CHILDREN["LDB-1"], 0.6, W - 0.6, 9.9, incomer_text("LDB-1") + " (Sheet 2)"),
                ("ELDB-1", CHILDREN["ELDB-1"], 0.6, 7.8, 5.6, incomer_text("ELDB-1") + " (Sheet 2)"),
            ],
            mode,
        ),
    ]
    return figs


if __name__ == "__main__":
    for mode in ("lf", "sc"):
        figs = sheets(mode)
        with PdfPages(OUT / f"sld_{mode}.pdf") as pdf:
            for k, fig in enumerate(figs, 1):
                pdf.savefig(fig)
                fig.savefig(OUT / f"sld_{mode}_{k}.png", dpi=110)
                plt.close(fig)
        print(mode, len(figs), "sheets")
