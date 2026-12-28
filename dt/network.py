"""pandapower model of the 415 V network of the industrial plant (the 'network' half of the Digital Twin).

The sizing engine checks every feeder on its own, like the spreadsheet. The
network model adds what a spreadsheet cannot do:

* load flow: cumulative voltage drop from the 415 V switchboard through
  sub-boards (MCC, ASB, lighting transformers) down to each load,
* IEC 60909 short circuit: the prospective I_k'' at every board, instead of
  the flat 65 kA rating used in the sheet.

Transformer and grid data are not in the case data; they come from
``Assumptions`` (see dt/config.py).
"""
from __future__ import annotations

import math

import pandapower as pp
import pandapower.shortcircuit as sc
import pandas as pd

from .config import Assumptions

SQRT3 = math.sqrt(3.0)

# Feeders kept out of service in the normal operating case: second incomer of a
# duplicated supply (A/B incomers, normal + emergency supply of LTR-2).
STANDBY_INCOMERS = {"C-024", "C-026", "C-027", "C-085", "C-086"}


def build_network(feeders: pd.DataFrame, cable_choice: pd.DataFrame, a: Assumptions,
                  diversity: float = 1.0, standby_tags: set[str] | None = None) -> pp.pandapowerNet:
    """Build the network.

    cable_choice: one row per cable_id with columns runs, R_ohm_km, X_ohm_km, Iz_total_A.
    standby_tags: loads that are off in the operating case (duty 'S' in the load list).
    diversity:   scaling of the remaining loads (1.0 = every running load at full load).
    """
    standby_tags = standby_tags or set()
    net = pp.create_empty_network(name="Industrial plant 415 V", f_hz=50.0)
    v_lv = a.v_nominal_V / 1000
    mv = pp.create_bus(net, vn_kv=a.mv_kV, name="SWB-6.6")
    pp.create_ext_grid(net, mv, vm_pu=1.0, s_sc_max_mva=a.mv_sc_MVA, rx_max=0.1,
                       s_sc_min_mva=a.mv_sc_MVA * 0.8, rx_min=0.1)

    bus_of: dict[str, int] = {}

    def bus(tag: str) -> int:
        if tag not in bus_of:
            bus_of[tag] = pp.create_bus(net, vn_kv=v_lv, name=tag)
        return bus_of[tag]

    for board, kva in a.trafo_kVA.items():
        pp.create_transformer_from_parameters(
            net, hv_bus=mv, lv_bus=bus(board), sn_mva=kva / 1000, vn_hv_kv=a.mv_kV, vn_lv_kv=v_lv,
            vk_percent=a.trafo_vk_pct, vkr_percent=a.trafo_vkr_pct, pfe_kw=0, i0_percent=0,
            name=f"TR {board}")

    # lighting transformers (415/415 V): feeders end at the primary, start at the secondary
    ltr_tags = sorted(set(feeders["to_tag"]).union(feeders["from_tag"]))
    ltr_tags = [t for t in ltr_tags if t.startswith("LTR-")]
    secondary = {}
    for t in ltr_tags:
        prim = bus(t)
        sec = pp.create_bus(net, vn_kv=v_lv, name=f"{t} sec")
        secondary[t] = sec
        pp.create_transformer_from_parameters(
            net, hv_bus=prim, lv_bus=sec, sn_mva=a.ltr_kVA / 1000, vn_hv_kv=v_lv, vn_lv_kv=v_lv,
            vk_percent=a.ltr_vk_pct, vkr_percent=1.5, pfe_kw=0, i0_percent=0, name=t)

    boards = set(feeders["from_tag"])
    choice = cable_choice.set_index("cable_id")
    for _, f in feeders.iterrows():
        cid = f["cable_id"]
        c = choice.loc[cid]
        fb = secondary.get(f["from_tag"], None) if f["from_tag"] in secondary else bus(f["from_tag"])
        leaf = f["to_tag"] not in boards and not f["to_tag"].startswith("LTR-")
        # a leaf fed by several cables (e.g. UPS normal/bypass) gets one end bus per cable
        tb = pp.create_bus(net, vn_kv=v_lv, name=f"{f['to_tag']} ({cid})") if leaf else bus(f["to_tag"])
        runs = int(c["runs"])
        pp.create_line_from_parameters(
            net, fb, tb, length_km=f["length_with_margin_m"] / 1000,
            r_ohm_per_km=c["R_ohm_km"], x_ohm_per_km=c["X_ohm_km"], c_nf_per_km=0.0,
            max_i_ka=c["Iz_total_A"] / runs / 1000, parallel=runs, name=cid,
            in_service=cid not in STANDBY_INCOMERS, endtemp_degree=90.0)
        if leaf:
            scale = 0.0 if f["to_tag"] in standby_tags else diversity
            p_kw = SQRT3 * a.v_nominal_V * f["FLC_corrected_A"] * f["pf"] / 1000 * scale
            q_kvar = p_kw * math.tan(math.acos(min(f["pf"], 0.9999)))
            pp.create_load(net, tb, p_mw=p_kw / 1000, q_mvar=q_kvar / 1000, name=f["to_tag"])
    net["bus_of"] = bus_of
    net["ltr_secondary"] = secondary
    return net


def run_load_flow(net: pp.pandapowerNet, feeders: pd.DataFrame, a: Assumptions) -> pd.DataFrame:
    pp.runpp(net, algorithm="nr", init="flat", calculate_voltage_angles=False, numba=False)
    vm = net.res_bus["vm_pu"]
    bus_of = net["bus_of"]
    # a VFD regulates its output voltage, so the drop is counted again from the VFD panel
    sources = set(a.trafo_kVA) | {t for t in feeders["from_tag"] if t.startswith("VFD-")}
    live = feeders[~feeders["cable_id"].isin(STANDBY_INCOMERS)]
    parent = dict(zip(live["to_tag"], live["from_tag"], strict=False))

    def path_of(tag: str) -> list[str]:
        path = [tag]
        while path[-1] not in sources and path[-1] in parent and len(path) < 20:
            path.append(parent[path[-1]])
        return path

    rows = []
    for li, line in net.line.iterrows():
        if not line["in_service"]:
            continue
        f = feeders[feeders["cable_id"] == line["name"]].iloc[0]
        path = path_of(f["to_tag"])
        src = path[-1] if path[-1] in sources else None
        v_to = vm.at[line["to_bus"]]
        src_v = vm.at[bus_of[src]] if src else float("nan")
        is_light = any(t.startswith("LTR-") for t in path)
        limit = a.vd_total_limit_lighting_pct if is_light else a.vd_total_limit_other_pct
        vd_total = (src_v - v_to) * 100
        rows.append({
            "cable_id": line["name"], "from_tag": f["from_tag"], "to_tag": f["to_tag"],
            "source": src, "path": " > ".join(reversed(path)),
            "v_end_pu": v_to, "vd_total_pct": vd_total, "vd_total_limit_pct": limit,
            "ok_vd_total": vd_total <= limit + 1e-9,
            "loading_pct": net.res_line.at[li, "loading_percent"],
            "i_ka": net.res_line.at[li, "i_ka"],
        })
    return pd.DataFrame(rows)


def run_short_circuit(net: pp.pandapowerNet) -> pd.DataFrame:
    sc.calc_sc(net, case="max", ip=False, ith=False, branch_results=False)
    res = net.res_bus_sc[["ikss_ka"]].join(net.bus[["name", "vn_kv"]])
    return res.reset_index(names="bus")


def standby_from_load_list(loads: pd.DataFrame) -> set[str]:
    return set(loads.loc[loads["duty"] == "S", "tag"])


def ik_by_board(net: pp.pandapowerNet) -> dict[str, float]:
    """Prospective I_k'' (kA) at every board/bus a feeder starts from."""
    res = run_short_circuit(net).set_index("bus")["ikss_ka"]
    out = {tag: float(res.at[b]) for tag, b in net["bus_of"].items()}
    for tag, b in net["ltr_secondary"].items():
        out[tag] = float(res.at[b])  # feeders leaving an LTR start at its secondary
    return {k: v for k, v in out.items() if v == v}  # drop NaN (de-energised standby buses)


def cable_choice_from(sized: pd.DataFrame, lib: pd.DataFrame, which: str = "design") -> pd.DataFrame:
    """Turn size_all() results into the line parameters of the network model."""
    rows = []
    for _, r in sized.iterrows():
        label = r[f"{which}_size"] if f"{which}_size" in r and isinstance(r[f"{which}_size"], str) else r["design_size"]
        runs_s, rest = label.split("x", 1)
        area = float(rest.split("x")[1].split()[0])
        cond = rest.split()[-1]
        opt = lib[(lib["conductor"] == cond) & (lib["area_mm2"] == area)].iloc[0]
        iz = opt["ampacity_ground_A"] if r["installation"] == "GROUND" else opt["ampacity_air_A"]
        runs = int(runs_s)
        rows.append({"cable_id": r["cable_id"], "runs": runs, "R_ohm_km": opt["R_ohm_per_km_90C"],
                     "X_ohm_km": opt["X_ohm_per_km"], "Iz_total_A": runs * iz * r["derating"]})
    return pd.DataFrame(rows)
