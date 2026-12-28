"""Streamlit decision-support interface of the design-time Digital Twin.

Run:  .venv/bin/streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from dt.ai import Recommender, ai_assisted  # noqa: E402
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library, use_demo_data_if_missing  # noqa: E402
from dt.scenarios import features as scenario_features  # noqa: E402
from dt.scenarios import generate  # noqa: E402
from dt.sizing import design_option, evaluate, governing, search_feeder, to_input  # noqa: E402
from dt.twin import run_twin  # noqa: E402

st.set_page_config(page_title="Industrial Plant: Feeder Design Digital Twin", layout="wide")

OK, FAIL = "pass", "FAIL"
DEMO = use_demo_data_if_missing()  # synthetic plant when the confidential case data are absent


# ---------------------------------------------------------------------------
# sidebar: assumptions
# ---------------------------------------------------------------------------
st.sidebar.header("Design assumptions")
st.sidebar.caption("Values not in the case data. Change them and the twin re-runs.")
with st.sidebar.expander("Short circuit", expanded=True):
    sc_source = st.radio(
        "Fault current used for the withstand check",
        ["rating", "dt"],
        format_func=lambda s: {
            "rating": "Board rating (65 kA, as in sheet)",
            "dt": "I_k'' from the DT (IEC 60909)",
        }[s],
    )
    ik = st.number_input("Board rating I_k [kA]", 10.0, 100.0, 65.0, 5.0)
    t_m = st.number_input("Clearing time, ACB motor feeders [s]", 0.05, 1.0, 0.25, 0.05)
    t_p = st.number_input("Clearing time, ACB power feeders [s]", 0.05, 1.0, 1.0, 0.05)
with st.sidebar.expander("Search space"):
    policy = st.selectbox(
        "Conductor",
        ["as_designed", "cu_up_to_16", "any"],
        format_func=lambda s: {
            "as_designed": "Same as design",
            "cu_up_to_16": "Cu <= 16 mm2, else Al",
            "any": "Any (Cu or Al)",
        }[s],
    )
    max_runs = st.slider("Max. parallel runs", 1, 8, 6)
    objective = st.radio(
        "Objective",
        ["capex", "toc"],
        format_func=lambda s: {"capex": "Lowest capex", "toc": "Lowest total cost (capex + losses)"}[s],
    )
with st.sidebar.expander("Network"):
    diversity = st.slider("Load diversity (running loads)", 0.5, 1.0, 0.8, 0.05)
    tr_kva = st.number_input("PMCC-1 transformer [kVA]", 1000.0, 4000.0, 2500.0, 100.0)
    vk = st.number_input("Transformer u_k [%]", 4.0, 10.0, 6.25, 0.25)
    repair = st.checkbox("Verification loop (fix cumulative VD)", True)
with st.sidebar.expander("Cost index"):
    e_price = st.number_input("Energy price [EUR/kWh]", 0.0, 1.0, 0.10, 0.01)
    years = st.slider("Lifetime [years]", 5, 40, 20)

a = Assumptions(
    sc_current_source=sc_source,
    ik_switchboard_kA=ik,
    t_clear_acb_motor_s=t_m,
    t_clear_acb_power_s=t_p,
    conductor_policy=policy,
    max_runs=max_runs,
    objective=objective,
    trafo_vk_pct=vk,
    energy_price_eur_kwh=e_price,
    years=years,
)
a.trafo_kVA = {**a.trafo_kVA, "PMCC-1": tr_kva}


def a_key(a: Assumptions) -> tuple:
    d = a.to_dict()
    d["trafo_kVA"] = tuple(sorted(d["trafo_kVA"].items()))
    return tuple(sorted(d.items()))


def unkey(key: tuple) -> dict:
    d = dict(key)
    d["trafo_kVA"] = dict(d["trafo_kVA"])
    return d


@st.cache_data(show_spinner="Running the Digital Twin ...")
def twin_cached(key: tuple, diversity: float, repair: bool):
    return run_twin(Assumptions(**unkey(key)), diversity=diversity, repair=repair)


res = twin_cached(a_key(a), diversity, repair)

# ---------------------------------------------------------------------------
# AI recommender: AI proposes k cables, the Digital Twin verifies them
# ---------------------------------------------------------------------------
MODEL_PATH = ROOT / "models" / "cable_recommender.joblib"


@st.cache_resource(show_spinner="Loading the AI model ...")
def load_recommender(mtime: float) -> Recommender:
    return Recommender.load(MODEL_PATH)


@st.cache_resource(show_spinner="Training the demo AI model ...")
def demo_recommender() -> Recommender:
    """Small random forest for the synthetic demo plant (kept in memory, not saved)."""
    return Recommender.fit(generate(load_feeders(), load_library(), Assumptions(), 60, "train", seed=7), "rf")


def get_recommender() -> Recommender | None:
    if DEMO:
        return demo_recommender()
    return load_recommender(MODEL_PATH.stat().st_mtime) if MODEL_PATH.exists() else None


def train_recommender() -> None:
    """Same training data and model as scripts/train_ai.py (final model, without cross-validation)."""
    with st.spinner(
        "Labelling 25,728 scenarios with the Digital Twin and training the random forest (1-3 min) ..."
    ):
        scen = generate(load_feeders(), load_library(), Assumptions(), 200, "train", seed=7)
        rec = Recommender.fit(scen, "rf")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        rec.save(MODEL_PATH)
    load_recommender.clear()


def ai_panel(fi, ik_kA, n_exhaustive: int, dt_best: dict | None, key: str) -> None:
    st.subheader("AI recommendation: the AI proposes, the Digital Twin verifies")
    rec = get_recommender()
    if rec is None:
        st.info(
            "No trained AI model found in models/. Train it once here, or run scripts/train_ai.py "
            "(which also writes the cross-validation results)."
        )
        if st.button("Train AI model now", key=f"train_{key}"):
            train_recommender()
            st.rerun()
        return
    k = st.slider("Number of AI proposals checked by the Digital Twin (k)", 1, 5, 3, key=f"k_{key}")
    out = ai_assisted(rec, scenario_features(fi), fi, lib, a, k=k, ik_kA=ik_kA)
    if out["proposals"]:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rank": i + 1,
                        "AI proposal": p["size"],
                        "AI probability": f"{100 * p['prob']:.1f} %",
                        "DT check": OK if p["feasible"] else FAIL,
                        "Failing criteria": governing(p),
                        "Capex index [EUR]": f"{p['capex_eur']:,.0f}",
                    }
                    for i, p in enumerate(out["proposals"])
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    best_ai = out["best"]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "AI-assisted selection",
        best_ai["size"] if best_ai else "none",
        "fallback: exhaustive search" if out["fallback"] else "verified AI proposal",
        delta_color="off",
    )
    c2.metric("DT evaluations", out["evaluations"], f"exhaustive search: {n_exhaustive}", delta_color="off")
    same = bool(best_ai and dt_best and best_ai["size"] == dt_best["size"])
    c3.metric("Same as exhaustive optimum", "yes" if same else "no")
    st.caption(
        "The model was trained with the default assumptions; the check uses the current sidebar settings. "
        "Every proposal is checked by the Digital Twin, and the engineer takes the decision."
    )


s = res.sized
feeders = load_feeders()
lib = load_library()

# ---------------------------------------------------------------------------
st.title("Industrial plant: design-time Digital Twin for LV feeder sizing")
if DEMO:
    st.info(
        "**Demo with synthetic data.** The plant, its feeders and the cable library shown here are fictional. "
        "The case data of the thesis are confidential and not included, so the numbers differ from the thesis."
    )
st.caption(
    f"415 V AC feeders of {'a fictional demo plant' if DEMO else 'an anonymised process unit'}. "
    "The DT checks the conventional design, searches every cable option and verifies the result in a "
    "pandapower network model (load flow + IEC 60909)."
)

tab_over, tab_feeder, tab_net, tab_whatif, tab_table = st.tabs(
    ["Overview", "Feeder check", "Network", "What-if", "All feeders"]
)

# ---------------------------------------------------------------------------
with tab_over:
    n = len(s)
    d_fail = int((~s["design_feasible"]).sum())
    net_d_fail = int((~s["design_ok_vd_total"].astype(bool)).sum())
    net_dt_fail = int((~s["dt_ok_vd_total"].astype(bool)).sum())
    c_d, c_dt = s["design_capex_eur"].sum(), s["dt_capex_eur"].sum()
    k = st.columns(5)
    k[0].metric("Feeders", n)
    k[1].metric("Design: feeder fails", d_fail, help="Corrected currents (motor efficiency included)")
    k[2].metric("Design: network VD fails", net_d_fail)
    k[3].metric("DT: network VD fails", net_dt_fail, help="After the verification loop")
    k[4].metric(
        "DT capex index", f"{c_dt:,.0f} EUR", f"{(c_dt - c_d) / c_d * 100:+.1f} %", delta_color="inverse"
    )
    st.caption(
        f"One full twin run: {res.runtime_s:.1f} s, {res.history[-1]['evaluations']:,} cable options "
        f"evaluated, verification loop iterations: {len(res.history) - 1}."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("DT selection compared with the design")
        vc = s["change"].value_counts().reset_index()
        vc.columns = ["change", "feeders"]
        st.plotly_chart(
            px.bar(
                vc,
                x="change",
                y="feeders",
                text="feeders",
                color="change",
                color_discrete_map={
                    "same": "#9aa5b1",
                    "smaller": "#2a9d8f",
                    "larger": "#e76f51",
                    "different": "#e9c46a",
                },
            ),
            use_container_width=True,
        )
    with c2:
        st.subheader("Why the design fails a check")
        fc = s.loc[~s["design_feasible"], "design_fails"].value_counts().reset_index()
        fc.columns = ["failed check", "feeders"]
        if fc.empty:
            st.success("Every feeder of the design passes all checks.")
        else:
            st.plotly_chart(
                px.bar(fc, x="feeders", y="failed check", orientation="h", text="feeders"),
                use_container_width=True,
            )

    st.subheader("Verification loop")
    st.dataframe(
        pd.DataFrame(res.history).rename(
            columns={
                "iteration": "Iteration",
                "network_vd_failures": "Cumulative-VD failures",
                "dt_capex_eur": "Capex index [EUR]",
                "evaluations": "Options evaluated",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
with tab_feeder:
    ids = s["cable_id"] + "  " + s["from_tag"] + " > " + s["to_tag"]
    pick = st.selectbox("Feeder", ids, index=0)
    cid = pick.split()[0]
    row = feeders[feeders["cable_id"] == cid].iloc[0]
    r = s[s["cable_id"] == cid].iloc[0]
    f = to_input(row, a)

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"**Load** {row['to_description']} ({row['feeder_type']}), {row['P_kW']:g} kW  \n"
        f"**FLC** {f.I_run:.1f} A, start {f.I_start:.0f} A  \n**pf** {f.pf}"
    )
    c2.markdown(
        f"**Route** {f.L_m:.0f} m incl. margin, {f.installation}  \n**Derating** {f.derating:.3f}  \n"
        f"**Protection** {f.protection}" + (f", t = {f.t_clear} s" if f.t_clear else "")
    )
    c3.markdown(
        f"**Limits** running VD {f.vd_limit} %, start VD {f.vd_start_limit or '-'} %  \n"
        f"**Path** {r.get('path', '')}"
    )

    best, n_eval, rows = search_feeder(
        f, lib, a, res.ik_board.get(f.from_tag) if a.sc_current_source == "dt" else None
    )
    d_opt = design_option(f, lib)
    ik_used = res.ik_board.get(f.from_tag) if a.sc_current_source == "dt" else None
    d = evaluate(f, d_opt, f.design_runs, a, ik_used)

    def card(title, ev):
        return pd.DataFrame(
            {
                "Check": ["Ampacity", "Running VD", "Starting VD", "Short circuit"],
                "Value": [
                    f"{f.I_run:.0f} A <= {ev['Iz_total_A']:.0f} A ({ev['util_pct']:.0f} %)",
                    f"{ev['vd_run_pct']:.2f} % <= {f.vd_limit} %",
                    f"{ev['vd_start_pct']:.2f} % <= {f.vd_start_limit} %" if f.I_start else "n/a",
                    f"{ev['runs'] * ev['area_mm2']:.0f} >= {ev['A_sc_req_mm2']:.0f} mm2"
                    if ev["A_sc_req_mm2"]
                    else "n/a (MCCB/fuse)",
                ],
                "Result": [
                    OK if ev["ok_ampacity"] else FAIL,
                    OK if ev["ok_vd_run"] else FAIL,
                    OK if ev["ok_vd_start"] else FAIL,
                    OK if ev["ok_sc"] else FAIL,
                ],
            }
        )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Conventional design: {d['size']}")
        st.dataframe(card("design", d), hide_index=True, use_container_width=True)
        st.caption(f"Capex index {d['capex_eur']:,.0f} EUR, losses {d['loss_kW']:.2f} kW")
    with c2:
        if best:
            st.subheader(f"DT selection: {best['size']}")
            st.dataframe(card("dt", best), hide_index=True, use_container_width=True)
            st.caption(
                f"Capex index {best['capex_eur']:,.0f} EUR, losses {best['loss_kW']:.2f} kW. "
                f"Network-verified choice: **{r['dt_size']}**"
                + (" (changed by the verification loop)" if r["repaired_in_loop"] else "")
            )
        else:
            st.error("No cable option in the library meets all checks.")

    ai_panel(f, ik_used, n_eval, best, "feeder")

    st.subheader(f"All {n_eval} options evaluated")
    cand = pd.DataFrame(rows)
    cand["status"] = [governing(x) for x in rows]
    fig = px.scatter(
        cand,
        x="capex_eur",
        y="vd_run_pct",
        color="feasible",
        symbol="conductor",
        hover_data=["size", "status", "util_pct", "vd_start_pct"],
        color_discrete_map={True: "#2a9d8f", False: "#c9c9c9"},
        labels={"capex_eur": "Capex index [EUR]", "vd_run_pct": "Running VD [%]"},
    )
    fig.add_hline(y=f.vd_limit, line_dash="dash", annotation_text="VD limit")
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
with tab_net:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Cumulative voltage drop from the 415 V switchboard")
        which = st.radio(
            "Cables in the network", ["Conventional design", "DT selection (verified)"], horizontal=True
        )
        lf = res.lf_design if which.startswith("Conv") else res.lf_dt
        lf = lf.sort_values("vd_total_pct", ascending=False).head(30)
        fig = px.bar(
            lf,
            x="vd_total_pct",
            y="cable_id",
            orientation="h",
            color="ok_vd_total",
            color_discrete_map={True: "#2a9d8f", False: "#e76f51"},
            hover_data=["path", "loading_pct"],
            labels={"vd_total_pct": "Cumulative VD [%]", "cable_id": "", "ok_vd_total": "Within limit"},
        )
        fig.update_layout(height=700, yaxis={"autorange": "reversed"})
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Limits: 6 % for lighting, 8 % for other loads (IEC 60364-5-52, Annex G). "
            "For VFD-fed motors the drop is counted from the VFD panel."
        )
    with c2:
        st.subheader("Short-circuit level per board")
        ikb = pd.DataFrame(
            [{"board": k, "Ik'' [kA]": v} for k, v in res.ik_board.items() if k in set(feeders["from_tag"])]
        ).sort_values("Ik'' [kA]", ascending=False)
        fig = px.bar(ikb, x="board", y="Ik'' [kA]")
        fig.add_hline(y=a.ik_switchboard_kA, line_dash="dash", annotation_text="rating used in the sheet")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "IEC 60909 maximum initial symmetrical current, from assumed transformer data. "
            "Motor contribution not included."
        )

# ---------------------------------------------------------------------------
with tab_whatif:
    st.subheader("What-if: size one feeder with changed inputs")
    base_id = st.selectbox("Start from feeder", s["cable_id"], key="wi")
    base = to_input(feeders[feeders["cable_id"] == base_id].iloc[0], a)
    c1, c2, c3 = st.columns(3)
    load_f = c1.slider("Load change [%]", -50, 100, 0, 5)
    len_f = c1.slider("Length change [%]", -50, 100, 0, 5)
    pf = c2.slider("Power factor", 0.6, 1.0, float(round(base.pf, 2)), 0.01)
    inst = c2.radio(
        "Installation", ["GROUND", "AIR"], index=0 if base.installation == "GROUND" else 1, horizontal=True
    )
    der = c3.slider("Derating factor", 0.3, 1.0, float(round(base.derating, 3)), 0.01)
    margin = c3.slider("Future load margin [%]", 0, 50, 0, 5)
    k_load = (1 + load_f / 100) * (1 + margin / 100)
    wf = replace(
        base,
        I_run=base.I_run * k_load * base.pf / pf,
        I_start=base.I_start * k_load,
        L_m=base.L_m * (1 + len_f / 100),
        pf=pf,
        installation=inst,
        derating=der,
    )
    ik_w = res.ik_board.get(wf.from_tag) if a.sc_current_source == "dt" else None
    best_w, n_w, _ = search_feeder(wf, lib, a, ik_w)
    c1, c2 = st.columns(2)
    c1.metric("Current", f"{wf.I_run:.1f} A", f"{wf.I_run - base.I_run:+.1f} A")
    if best_w:
        was = s.set_index("cable_id").at[base_id, "dt_size"]
        c2.metric("DT selection", best_w["size"], f"base case {was}", delta_color="off")
        st.write(
            f"Running VD {best_w['vd_run_pct']:.2f} % (limit {wf.vd_limit} %), utilisation "
            f"{best_w['util_pct']:.0f} %, capex index {best_w['capex_eur']:,.0f} EUR, {n_w} options evaluated."
        )
    else:
        c2.error("No feasible cable in the library for these inputs.")
    ai_panel(wf, ik_w, n_w, best_w, "whatif")

# ---------------------------------------------------------------------------
with tab_table:
    cols = [
        "cable_id",
        "from_tag",
        "to_tag",
        "feeder_type",
        "P_kW",
        "I_run_A",
        "L_m",
        "installation",
        "protection",
        "design_size",
        "design_fails",
        "design_vd_run_pct",
        "design_vd_total_pct",
        "dt_size",
        "dt_governing",
        "dt_vd_run_pct",
        "dt_vd_total_pct",
        "change",
        "repaired_in_loop",
        "design_capex_eur",
        "dt_capex_eur",
    ]
    only = st.checkbox("Only feeders where the DT disagrees with the design")
    view = s[cols] if not only else s.loc[s["change"] != "same", cols]
    st.dataframe(view.round(3), hide_index=True, use_container_width=True, height=600)
    st.download_button("Download CSV", view.to_csv(index=False), "dt_feeder_results.csv", "text/csv")
