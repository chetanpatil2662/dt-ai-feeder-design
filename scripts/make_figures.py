"""Result figures and table numbers for thesis Chapters 4 and 5.

Run:  .venv/bin/python scripts/make_figures.py   (after scripts/train_ai.py)
Writes thesis/figures/*.pdf and results/thesis_numbers.json
Every number in the result tables of the thesis comes from this script.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import grid_tables  # noqa: E402  (same folder: grid lines for the generated tables)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from dt.ai import Recommender, ai_assisted, evaluate_label  # noqa: E402
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library  # noqa: E402
from dt.scenarios import features, generate, label  # noqa: E402
from dt.sizing import governing, search_feeder, to_input, vd_pct  # noqa: E402
from dt.twin import run_twin  # noqa: E402

FIG = ROOT / "thesis" / "figures"
RES = ROOT / "results"

# --- style: Times-like serif, sizes for a 15 cm text width ------------------------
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
        "legend.fontsize": 8,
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
W = 5.9  # inch, full text width
C = {
    "blue": "#2c6e9b",
    "orange": "#d1793b",
    "green": "#3a8f6b",
    "red": "#b8453f",
    "grey": "#8c8c8c",
    "purple": "#7a5c9e",
    "light": "#c9d6e3",
}


def FAMILY_KEYS(f):  # noqa: N802  (kept as constant-style name)
    """Inputs that make two feeders identical (duty/standby pairs = one family)."""
    return (
        round(f.I_run, 1),
        round(f.L_m),
        f.installation,
        round(f.derating, 3),
        f.design_conductor,
        f.feeder_type,
        f.cores,
    )


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("figure", name)


def main() -> None:
    a, lib, feeders = Assumptions(), load_library(), load_feeders()
    bases = {r["cable_id"]: to_input(r, a) for _, r in feeders.iterrows()}
    N = {}

    # ======================================================================
    # 5.1 validation: DT with the sheet's own inputs vs the sheet's results
    # ======================================================================
    rows = []
    for _, r in feeders.iterrows():
        f = bases[r["cable_id"]]
        runs = f.design_runs
        vd = vd_pct(r["FLC_sheet_A"], runs, f.L_m, r["R_ohm_per_km"], r["X_ohm_per_km"], r["pf"], 415)
        vs = (
            vd_pct(
                r["Ist_sheet_A"], runs, f.L_m, r["R_ohm_per_km"], r["X_ohm_per_km"], r["pf_start"] or 0.3, 415
            )
            if r["vd_start_sheet_pct"] > 0
            else np.nan
        )
        flc_dt = r["FLC_corrected_A"]
        group = (
            "lighting"
            if r["from_tag"] in ("LDB-1", "ELDB-1")
            else ("motor" if r["feeder_type"] in ("DOL", "VFD") else "power")
        )
        rows.append(
            {
                "cable_id": r["cable_id"],
                "group": group,
                "vd_sheet": r["vd_run_sheet_pct"],
                "vd_dt": vd,
                "vs_sheet": r["vd_start_sheet_pct"] if r["vd_start_sheet_pct"] > 0 else np.nan,
                "vs_dt": vs,
                "flc_sheet": r["FLC_sheet_A"],
                "flc_dt": flc_dt,
            }
        )
    v = pd.DataFrame(rows)
    v["vd_dev"] = (v["vd_dt"] - v["vd_sheet"]).abs()
    v["vs_dev"] = (v["vs_dt"] - v["vs_sheet"]).abs()
    v["flc_dev_pct"] = (v["flc_dt"] / v["flc_sheet"] - 1) * 100
    nl = v[v["group"] != "lighting"]
    lt = v[v["group"] == "lighting"]
    N["validation"] = {
        "flc_mean_pct": v["flc_dev_pct"].mean(),
        "flc_max_pct": v["flc_dev_pct"].max(),
        "flc_n_differ": int((v["flc_dev_pct"] > 0.5).sum()),
        "n": len(v),
        "flc_motor_min_pct": v.loc[v["flc_dev_pct"] > 0.5, "flc_dev_pct"].min(),
        "vd_nonlight_mean": nl["vd_dev"].mean(),
        "vd_nonlight_max": nl["vd_dev"].max(),
        "n_nonlight": len(nl),
        "vd_light_ratio_mean": (lt["vd_sheet"] / lt["vd_dt"]).mean(),
        "n_light": len(lt),
        "vd_light_mean": lt["vd_dev"].mean(),
        "vd_light_max": lt["vd_dev"].max(),
        "vs_mean": v["vs_dev"].mean(),
        "vs_max": v["vs_dev"].max(),
        "n_start": int(v["vs_sheet"].notna().sum()),
    }

    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3))
    style = {"motor": (C["blue"], "o"), "power": (C["green"], "s"), "lighting": (C["orange"], "^")}
    for g, (col, mk) in style.items():
        d = v[v["group"] == g]
        ax[0].scatter(
            d["vd_sheet"], d["vd_dt"], s=14, c=col, marker=mk, label=f"{g} ({len(d)})", alpha=0.85, lw=0
        )
    m = max(v["vd_sheet"].max(), v["vd_dt"].max()) * 1.05
    ax[0].plot([0, m], [0, m], color="k", lw=0.8, label="DT = sheet")
    ax[0].plot(
        [0, m],
        [0, m / (2 / np.sqrt(3))],
        color=C["orange"],
        lw=0.8,
        ls="--",
        label=r"sheet $\times\sqrt{3}/2$",
    )
    ax[0].set(
        xlabel="Running VD, conventional sheet [%]",
        ylabel="Running VD, Digital Twin [%]",
        title="(a) Running voltage drop",
        xlim=(0, m),
        ylim=(0, m),
    )
    ax[0].legend(loc="upper left", frameon=False)
    d = v.dropna(subset=["vs_sheet"])
    ax[1].scatter(d["vs_sheet"], d["vs_dt"], s=14, c=C["blue"], lw=0, label=f"DOL/VFD motors ({len(d)})")
    m2 = d[["vs_sheet", "vs_dt"]].max().max() * 1.05
    ax[1].plot([0, m2], [0, m2], color="k", lw=0.8, label="DT = sheet")
    ax[1].set(
        xlabel="Starting VD, conventional sheet [%]",
        ylabel="Starting VD, Digital Twin [%]",
        title="(b) Starting voltage drop",
        xlim=(0, m2),
        ylim=(0, m2),
    )
    ax[1].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "fig_parity")

    # ======================================================================
    # Twin run (conventional design vs exhaustive DT), scenarios, OOF AI
    # ======================================================================
    twin = run_twin(a, diversity=0.8)
    s = twin.sized.set_index("cable_id")
    train = generate(feeders, lib, a, 200, "train", seed=7)  # identical to scripts/train_ai.py
    fam = {cid: FAMILY_KEYS(f) for cid, f in bases.items()}
    fam_id = {k: i for i, k in enumerate(sorted(set(fam.values()), key=str))}
    train["family"] = train["cable_id"].map(lambda c: fam_id[fam[c]])

    # ---- Ch.4 class distribution + why candidates fail ----------------------------
    lab = train.loc[train["label"] != "none", "label"].value_counts()
    top = lab.head(20)
    fail_counts = {"feasible": 0, "ampacity": 0, "running VD": 0, "starting VD": 0, "short circuit": 0}
    for f in bases.values():
        _, _, cand = search_feeder(f, lib, a)
        for ev in cand:
            if ev["feasible"]:
                fail_counts["feasible"] += 1
            else:
                for k_ in ("ampacity", "running VD", "starting VD", "short circuit"):
                    if k_ in governing(ev):
                        fail_counts[k_] += 1
    n_cand = sum(len(search_feeder(f, lib, a)[2]) for f in bases.values())
    N["dataset"] = {
        "scenarios": len(train),
        "per_feeder": 200,
        "classes": int(lab.size),
        "none_pct": 100 * (train["label"] == "none").mean(),
        "top_class": top.index[0],
        "top_class_pct": 100 * top.iloc[0] / lab.sum(),
        "top20_pct": 100 * top.sum() / lab.sum(),
        "candidates_base": n_cand,
        "candidates_feasible_pct": 100 * fail_counts["feasible"] / n_cand,
        **{f"fail_{k}": v_ for k, v_ in fail_counts.items()},
    }
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.85), gridspec_kw={"width_ratios": [2.2, 1]})
    ax[0].bar(range(len(top)), 100 * top.values / lab.sum(), color=C["blue"])
    ax[0].set_xticks(range(len(top)), list(top.index), fontsize=7, rotation=60, ha="right")
    ax[0].set(
        ylabel="Share of scenarios [%]", title=f"(a) Optimal cable, 20 most frequent of {lab.size} classes"
    )
    ax[0].grid(axis="x", visible=False)
    keys = ["feasible", "ampacity", "running VD", "starting VD", "short circuit"]
    vals = [100 * fail_counts[k] / n_cand for k in keys]
    ax[1].barh(keys[::-1], vals[::-1], color=[C["red"]] * 4 + [C["green"]])
    for i, val in enumerate(vals[::-1]):
        ax[1].text(val + 1, i, f"{val:.0f} %", va="center", fontsize=7.5)
    ax[1].set(
        xlabel="Share of candidates [%]",
        title=f"(b) {n_cand:,} candidates, real feeders",
        xlim=(0, max(vals) * 1.3),
    )
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_class_distribution")

    # ---- out-of-fold models: base feeders (three approaches) + one-at-a-time sensitivity
    grids = {
        "Load": ("k_load", np.round(np.arange(0.5, 1.81, 0.1), 2), (0.7, 1.3)),
        "Power factor": ("d_pf", np.round(np.arange(-0.10, 0.101, 0.025), 3), (-0.05, 0.05)),
        "Length": ("k_len", np.round(np.arange(0.5, 1.81, 0.1), 2), (0.7, 1.3)),
        "Derating (temperature, grouping)": ("k_der", np.round(np.arange(0.7, 1.31, 0.05), 2), (0.9, 1.1)),
        "Future-load margin": ("margin", np.round(np.arange(0.0, 0.51, 0.05), 2), (0.0, 0.25)),
    }

    def variant(f, kind, val):
        if kind == "k_load":
            return replace(f, I_run=f.I_run * val, I_start=f.I_start * val)
        if kind == "d_pf":
            pf = float(np.clip(f.pf + val, 0.6, 0.98))
            return replace(f, pf=pf, I_run=f.I_run * f.pf / pf)
        if kind == "k_len":
            return replace(f, L_m=f.L_m * val)
        if kind == "k_der":
            return replace(f, derating=float(np.clip(f.derating * val, 0.3, 1.0)))
        if kind == "margin":
            return replace(f, I_run=f.I_run * (1 + val), I_start=f.I_start * (1 + val))
        raise ValueError(kind)

    base_rows, oat, y_true, y_pred = [], [], [], []
    gkf = GroupKFold(n_splits=5)
    for fold, (tr, te) in enumerate(gkf.split(train, groups=train["family"])):
        rec = Recommender.fit(train.iloc[tr], "rf")
        te_set = train.iloc[te]
        te_set = te_set[te_set["label"] != "none"]
        pred = rec.model.predict(te_set[rec.features].values)
        y_true += list(te_set["label"])
        y_pred += list(pred)
        for cid in te_set["cable_id"].unique():
            f = bases[cid]
            out = ai_assisted(rec, features(f), f, lib, a, k=3)
            b = out["best"]
            base_rows.append(
                {
                    "cable_id": cid,
                    "ai_size": b["size"],
                    "ai_capex": b["capex_eur"],
                    "ai_loss": b["loss_kW"],
                    "ai_area": b["area_mm2"] * b["runs"],
                    "ai_evals": out["evaluations"],
                    "ai_fallback": out["fallback"],
                }
            )
            infl = [("Installation change", "inst", 1.0)]
            for name, (kind, grid, _rng) in grids.items():
                for val in grid:
                    infl.append((name, kind, val))
            for name, kind, val in infl:
                if kind == "inst":
                    inst = "AIR" if f.installation == "GROUND" else "GROUND"
                    g = replace(f, installation=inst, derating=0.623 if inst == "AIR" else 0.3888)
                    inside = True
                else:
                    g = variant(f, kind, val)
                    lo, hi = grids[name][2]
                    inside = lo - 1e-9 <= val <= hi + 1e-9
                best, n_ex, _ = search_feeder(g, lib, a)
                if best is None:
                    continue
                ranked = rec.ranked(features(g), g, lib, a)
                top1 = ranked[0][0] if ranked else None
                ev = evaluate_label(g, top1, lib, a) if top1 else None
                res = ai_assisted(rec, features(g), g, lib, a, k=3)
                oat.append(
                    {
                        "param": name,
                        "value": val,
                        "inside": inside,
                        "top1_exact": top1 == label(best),
                        "top1_feasible": bool(ev and ev["feasible"]),
                        "fallback": res["fallback"],
                        "final_feasible": bool(res["best"] and res["best"]["feasible"]),
                        "evals_ai": res["evaluations"],
                        "evals_ex": n_ex,
                    }
                )
        print("fold", fold, "done")
    ai = pd.DataFrame(base_rows).set_index("cable_id")
    oat = pd.DataFrame(oat)
    oat.to_csv(RES / "ai_sensitivity_oat.csv", index=False)

    # ---- 5.2 model comparison table --------------------------------------------------
    cv = pd.read_csv(RES / "ai_cv_summary.csv")

    def cvv(model, k, col, st="test"):
        return float(cv[(cv["model"] == model) & (cv["k"] == k) & (cv["set"] == st)][col].iloc[0])

    N["models"] = {
        m_: {
            "top1_exact": cvv(m_, 1, "top1_exact_%"),
            "top1_feasible": cvv(m_, 1, "top1_feasible_%"),
            "opt_k3": cvv(m_, 3, "final_optimal_%"),
            "fallback_k3": cvv(m_, 3, "fallback_%"),
            "gap_k3": cvv(m_, 3, "mean_cost_gap_%"),
            "evals_k3": cvv(m_, 3, "evals_ai"),
            "red_k3": cvv(m_, 3, "eval_reduction_%"),
            "stress_top1_feasible": cvv(m_, 1, "top1_feasible_%", "stress"),
            "stress_opt_k3": cvv(m_, 3, "final_optimal_%", "stress"),
        }
        for m_ in ("rf", "hgb")
    }
    N["test_scenarios"] = int(cv[(cv["set"] == "test")]["scenarios"].iloc[0])
    N["stress_scenarios"] = int(cv[(cv["set"] == "stress")]["scenarios"].iloc[0])

    # ---- confusion matrix (RF, out-of-fold top-1), 12 most frequent classes ordered by total area
    yt, yp = pd.Series(y_true), pd.Series(y_pred)
    N["oof_top1_exact"] = 100 * (yt == yp).mean()

    def area_key(l_):
        r_, rest = l_.split("x", 1)
        ar, cond = rest.split()
        return (cond, int(r_) * float(ar))

    cls = sorted(yt.value_counts().head(12).index, key=area_key)
    yt2 = yt.where(yt.isin(cls), "other")
    yp2 = yp.where(yp.isin(cls), "other")
    order = cls + ["other"]
    cm = pd.crosstab(yt2, yp2).reindex(index=order, columns=order, fill_value=0)
    cmn = cm.div(cm.sum(axis=1), axis=0) * 100
    N["confusion_diag_mean"] = float(np.mean(np.diag(cmn.values)))
    fig, ax = plt.subplots(figsize=(W * 0.72, W * 0.6))
    im = ax.imshow(cmn.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    for i in range(len(order)):
        for j in range(len(order)):
            val = cmn.values[i, j]
            if val >= 1:
                ax.text(
                    j,
                    i,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if val > 55 else "black",
                )
    ax.set(xlabel="Predicted cable (top-1)", ylabel="Optimal cable (exhaustive DT search)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Share of row [%]")
    fig.tight_layout()
    save(fig, "fig_confusion")

    # ---- feature importance ---------------------------------------------------------
    imp = pd.read_csv(RES / "ai_feature_importance.csv", index_col=0)["importance"].sort_values()
    nice = {
        "IL_run": r"$I\cdot L$ / VD limit (running)",
        "I_req": r"$I_{FLC}$ / derating",
        "I_run": r"$I_{FLC}$",
        "IL_start": r"$I_{start}\cdot L$ / VD limit (start)",
        "L_m": "Length",
        "cu": "Copper (design)",
        "pf": "Power factor",
        "derating": "Derating factor",
        "cores": "Cores",
        "vd_limit": "VD limit (running)",
        "I_start": r"$I_{start}$",
        "t_clear": "Clearing time",
        "acb": "ACB-fed",
        "ground": "Buried",
        "dol": "DOL motor",
        "vd_start_limit": "VD limit (start)",
        "vfd": "VFD motor",
        "pf_start": "Starting pf",
    }
    phys = {"IL_run", "I_req", "IL_start"}
    fig, ax = plt.subplots(figsize=(W, 2.3))
    ax.barh(
        [nice[i] for i in imp.index],
        imp.values * 100,
        color=[C["orange"] if i in phys else C["blue"] for i in imp.index],
    )
    ax.set(xlabel="Mean decrease in impurity [%]")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=C["orange"], label="physics-informed feature"),
            Patch(color=C["blue"], label="raw design input"),
        ],
        loc="lower right",
        frameon=False,
    )
    fig.tight_layout()
    save(fig, "fig_feature_importance")
    N["importance_physics_pct"] = 100 * imp[list(phys)].sum()

    # ---- 5.3 simulations per approach -------------------------------------------------
    ps = pd.read_csv(RES / "ai_scenario_results.csv")
    rf_test = ps[(ps["model"] == "rf") & (ps["set"] == "test")]
    labels_, data_ = ["Exhaustive\nDT search"], [rf_test[rf_test["k"] == 1]["n_eval_exhaustive"].values]
    for k in (1, 3, 5):
        labels_.append(f"AI-assisted\nk = {k}")
        data_.append(rf_test[rf_test["k"] == k]["evaluations"].values)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.6, 1]})
    means = [d.mean() for d in data_]
    bars = ax[0].bar(labels_, means, color=[C["grey"], C["light"], C["blue"], C["light"]])
    for b_, mval in zip(bars, means, strict=False):
        ax[0].text(b_.get_x() + b_.get_width() / 2, mval + 0.6, f"{mval:.1f}", ha="center", fontsize=8)
    ax[0].set(
        ylabel="DT evaluations per feeder (mean)", title=f"(a) Test scenarios ({N['test_scenarios']:,})"
    )
    ax[0].grid(axis="x", visible=False)
    fb = [100 * rf_test[rf_test["k"] == k]["fallback"].mean() for k in (1, 3, 5)]
    fbs = [
        100 * ps[(ps["model"] == "rf") & (ps["set"] == "stress") & (ps["k"] == k)]["fallback"].mean()
        for k in (1, 3, 5)
    ]
    x = np.arange(3)
    ax[1].bar(x - 0.18, fb, 0.36, color=C["blue"], label="test")
    ax[1].bar(x + 0.18, fbs, 0.36, color=C["orange"], label="stress")
    ax[1].set_xticks(x, ["k = 1", "k = 3", "k = 5"])
    ax[1].set(ylabel="Fallback to full search [%]", title="(b) Fallback rate")
    ax[1].legend(frameon=False)
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_simulations")
    N["runtime_ms_ai_k3"] = float(rf_test[rf_test["k"] == 3]["ms"].mean())

    # ---- 5.4 cost and losses per approach -----------------------------------------------
    hours = 8760 * a.loss_factor
    s = s.join(ai, how="left")
    conv_ok = s["design_feasible"].astype(bool)
    over_conv = int(((s["design_area_total"] > s["dt_area_total"]) & conv_ok).sum())
    N["cost"] = {
        "conv_capex": s["design_capex_eur"].sum(),
        "dt_capex_feeder": None,
        "conv_loss_mwh": s["design_loss_kW"].sum() * hours / 1000,
        "conv_fail": int((~conv_ok).sum()),
        "conv_over": over_conv,
        "ai_capex": s["ai_capex"].sum(),
        "ai_loss_mwh": s["ai_loss"].sum() * hours / 1000,
        "ai_fail": 0,
        "ai_fallback": int(s["ai_fallback"].sum()),
    }
    # exhaustive per feeder (before network loop) for a like-for-like comparison with the AI
    ex = []
    for cid, f in bases.items():
        b, n_, _ = search_feeder(f, lib, a)
        ex.append(
            {
                "cable_id": cid,
                "ex_capex": b["capex_eur"],
                "ex_loss": b["loss_kW"],
                "ex_size": b["size"],
                "ex_area": b["area_mm2"] * b["runs"],
                "ex_n": n_,
            }
        )
    ex = pd.DataFrame(ex).set_index("cable_id")
    s = s.join(ex)
    N["cost"]["conv_over"] = int(((s["ex_capex"] < s["design_capex_eur"] - 1) & conv_ok).sum())
    N["cost"].update(
        {
            "ex_capex": s["ex_capex"].sum(),
            "ex_loss_mwh": s["ex_loss"].sum() * hours / 1000,
            "ex_evals": int(s["ex_n"].sum()),
            "ai_evals": int(s["ai_evals"].sum()),
            "ai_same_as_ex": int((s["ai_size"] == s["ex_size"]).sum()),
            "ai_over": int((s["ai_capex"] > s["ex_capex"] + 1e-6).sum()),
            "net_capex": s["dt_capex_eur"].sum(),
            "net_loss_mwh": s["dt_loss_kW"].sum() * hours / 1000,
            "net_repaired": int(s["repaired_in_loop"].sum()),
            "smaller": int((s["change"] == "smaller").sum()),
            "larger": int((s["change"] == "larger").sum()),
            "saving_over": float(
                (
                    s.loc[(s["ex_area"] < s["design_area_total"]) & conv_ok, "design_capex_eur"]
                    - s.loc[(s["ex_area"] < s["design_area_total"]) & conv_ok, "ex_capex"]
                ).sum()
            ),
        }
    )
    d_cap = s["ex_capex"] - s["design_capex_eur"]
    d_los = (s["ex_loss"] - s["design_loss_kW"]) * hours / 1000
    cat = np.where(~conv_ok, "design fails a check", np.where(d_cap < -1, "design over-sized", "no change"))
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for c_, col, mk in (
        ("no change", C["grey"], "o"),
        ("design over-sized", C["green"], "s"),
        ("design fails a check", C["red"], "^"),
    ):
        msk = cat == c_
        ax.scatter(
            d_cap[msk] / 1000,
            d_los[msk],
            s=18,
            c=col,
            marker=mk,
            lw=0,
            alpha=0.85,
            label=f"{c_} ({int(msk.sum())})",
        )
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set(
        xlabel="Change in cable cost index, DT optimum minus design [kEUR]", ylabel="Change in losses [MWh/a]"
    )
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_cost_losses")

    # ---- 5.5 robustness table + sensitivity figure -------------------------------------
    rob = (
        oat.groupby("param")
        .agg(
            n=("top1_exact", "size"),
            top1=("top1_exact", "mean"),
            feas=("top1_feasible", "mean"),
            fb=("fallback", "mean"),
            final=("final_feasible", "mean"),
        )
        .mul([1, 100, 100, 100, 100], axis=1)
    )
    rob_out = (
        oat[~oat["inside"]].groupby("param").agg(top1=("top1_exact", "mean"), feas=("top1_feasible", "mean"))
        * 100
    )
    N["robustness"] = {
        p: {
            **{k_: float(v_) for k_, v_ in rob.loc[p].items()},
            **(
                {"top1_out": float(rob_out.loc[p, "top1"]), "feas_out": float(rob_out.loc[p, "feas"])}
                if p in rob_out.index
                else {}
            ),
        }
        for p in rob.index
    }
    st = ps[(ps["model"] == "rf") & (ps["set"] == "stress")]
    N["robustness"]["Combined (stress set)"] = {
        "n": int((st["k"] == 1).sum()),
        "top1": 100 * st[st["k"] == 1]["top1_exact"].mean(),
        "feas": 100 * st[st["k"] == 1]["top1_feasible"].mean(),
        "fb": 100 * st[st["k"] == 3]["fallback"].mean(),
        "final": 100.0,
    }
    N["oat_scenarios"] = len(oat)
    N["oat_final_feasible_pct"] = 100 * oat["final_feasible"].mean()

    fig, axs = plt.subplots(1, 5, figsize=(W, 2.0), sharey=True)
    xl = {
        "Load": "Load factor [-]",
        "Power factor": r"$\Delta$ pf [-]",
        "Length": "Length factor [-]",
        "Derating (temperature, grouping)": "Derating factor [-]",
        "Future-load margin": "Margin [-]",
    }
    for ax_, (name, (_kind, _grid, rng)) in zip(axs, grids.items(), strict=False):
        d = (
            oat[oat["param"] == name]
            .groupby("value")
            .agg(t=("top1_exact", "mean"), f=("top1_feasible", "mean"))
            * 100
        )
        ax_.axvspan(rng[0], rng[1], color=C["light"], alpha=0.5, lw=0)
        ax_.plot(d.index, d["f"], color=C["blue"], marker="o", ms=2.5, lw=1.2, label="top-1 feasible")
        ax_.plot(d.index, d["t"], color=C["orange"], marker="s", ms=2.5, lw=1.2, label="top-1 optimal")
        ax_.set_title(name.split(" (")[0], fontsize=8)
        ax_.set_xlabel(xl[name], fontsize=7.5)
        ax_.tick_params(labelsize=7)
        ax_.set_ylim(70, 101)
    axs[0].set_ylabel("Share of feeders [%]")
    axs[0].legend(loc="lower left", frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_sensitivity")

    N["twin"] = {
        "runtime_s": twin.runtime_s,
        "design_fail": int((~s["design_feasible"].astype(bool)).sum()),
        "net_design_fail": int((~s["design_ok_vd_total"].astype(bool)).sum()),
        "loop_hist": twin.history,
    }
    (RES / "thesis_numbers.json").write_text(json.dumps(N, indent=2, default=float))
    print(json.dumps(N, indent=1, default=float))


if __name__ == "__main__":
    main()
    grid_tables.main()
