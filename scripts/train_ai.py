"""Train and evaluate the AI cable recommender (thesis 4.6, 4.7, 5.2-5.5).

Run:  .venv/bin/python scripts/train_ai.py
Writes results/ai_*.csv, results/ai_summary.md and models/cable_recommender.joblib

Evaluation is grouped by feeder (GroupKFold): the model is always tested on
feeders it has never seen in training, so a scenario of the same feeder
cannot leak into the test set.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from dt.ai import Recommender, ai_assisted  # noqa: E402
from dt.config import Assumptions  # noqa: E402
from dt.data import load_feeders, load_library  # noqa: E402
from dt.scenarios import generate, input_from_row  # noqa: E402
from dt.sizing import design_option, evaluate, to_input  # noqa: E402

OUT, MODELS = ROOT / "results", ROOT / "models"
N_TRAIN, N_STRESS, FOLDS, KS = 200, 40, 5, (1, 3, 5)


def score(rec: Recommender, test: pd.DataFrame, bases: dict, lib, a, k: int) -> pd.DataFrame:
    rows = []
    test = test[test["label"] != "none"]
    if test.empty:
        return pd.DataFrame()
    P = rec.proba(test)
    for i, (_, r) in enumerate(test.iterrows()):
        f = input_from_row(bases[r["cable_id"]], r)
        t0 = time.perf_counter()
        out = ai_assisted(rec, r.to_dict(), f, lib, a, k=k, p=P[i])
        dt_ms = (time.perf_counter() - t0) * 1000
        best = out["best"]
        rows.append({
            "cable_id": r["cable_id"], "variant": r["variant"], "is_base": r["is_base"],
            "k_load": r["k_load"], "k_len": r["k_len"], "margin": r["margin"],
            "label": r["label"], "top1": out["top1"]["label"] if out["top1"] else None,
            "top1_exact": bool(out["top1"] and out["top1"]["label"] == r["label"]),
            "top1_feasible": bool(out["top1"] and out["top1"]["feasible"]),
            "final_exact": bool(best and f"{best['runs']}x{best['area_mm2']:g} {best['conductor']}" == r["label"]),
            "fallback": out["fallback"], "evaluations": out["evaluations"],
            "n_eval_exhaustive": r["n_eval_exhaustive"],
            "cost_gap_pct": (best["capex_eur"] / r["opt_capex"] - 1) * 100 if best else np.nan,
            "ms": dt_ms,
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    return {
        "scenarios": len(df),
        "top1_exact_%": 100 * df["top1_exact"].mean(),
        "top1_feasible_%": 100 * df["top1_feasible"].mean(),
        "final_optimal_%": 100 * df["final_exact"].mean(),
        "fallback_%": 100 * df["fallback"].mean(),
        "mean_cost_gap_%": df["cost_gap_pct"].mean(),
        "max_cost_gap_%": df["cost_gap_pct"].max(),
        "evals_ai": df["evaluations"].mean(),
        "evals_exhaustive": df["n_eval_exhaustive"].mean(),
        "eval_reduction_%": 100 * (1 - df["evaluations"].sum() / df["n_eval_exhaustive"].sum()),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    a, lib, feeders = Assumptions(), load_library(), load_feeders()
    bases = {row["cable_id"]: to_input(row, a) for _, row in feeders.iterrows()}

    # feeders with identical design inputs (A/B duty-standby pairs, repeated circuits) form one
    # "family"; a family is never split between training and test (no leakage through twins)
    sig = {cid: (round(f.I_run, 1), round(f.L_m), f.installation, round(f.derating, 3), f.design_conductor,
                 f.feeder_type, f.cores) for cid, f in bases.items()}
    fam_id = {s_: i for i, s_ in enumerate(sorted(set(sig.values()), key=str))}
    family = {cid: fam_id[s_] for cid, s_ in sig.items()}
    print(f"{len(bases)} feeders form {len(fam_id)} families of identical inputs")

    t0 = time.perf_counter()
    train = generate(feeders, lib, a, N_TRAIN, "train", seed=7)
    stress = generate(feeders, lib, a, N_STRESS, "stress", seed=11, include_base=False)
    train["family"] = train["cable_id"].map(family)
    t_label = time.perf_counter() - t0
    print(f"scenarios: train {len(train)}, stress {len(stress)}, labelled in {t_label:.1f} s")

    results, per_scen = [], []
    gkf = GroupKFold(n_splits=FOLDS)
    for kind in ("rf", "hgb"):
        for fold, (tr, te) in enumerate(gkf.split(train, groups=train["family"])):
            t1 = time.perf_counter()
            rec = Recommender.fit(train.iloc[tr], kind)
            t_fit = time.perf_counter() - t1
            test_ids = set(train.iloc[te]["cable_id"])
            for k in KS:
                for name, data in (("test", train.iloc[te]), ("stress", stress[stress["cable_id"].isin(test_ids)])):
                    sc = score(rec, data, bases, lib, a, k)
                    sc["model"], sc["k"], sc["set"], sc["fold"] = kind, k, name, fold
                    per_scen.append(sc)
            print(f"{kind} fold {fold}: fit {t_fit:.1f} s")
    ps = pd.concat(per_scen, ignore_index=True)
    ps.to_csv(OUT / "ai_scenario_results.csv", index=False)

    for (kind, k, name), g in ps.groupby(["model", "k", "set"]):
        results.append({"model": kind, "k": k, "set": name, **summarise(g)})
    res = pd.DataFrame(results)
    res.to_csv(OUT / "ai_cv_summary.csv", index=False)

    # three approaches on the real (base-case) feeders, out-of-fold predictions, best model, k = 3
    best_kind = res[(res["set"] == "test") & (res["k"] == 3)].sort_values("final_optimal_%").iloc[-1]["model"]
    base = ps[(ps["is_base"]) & (ps["model"] == best_kind) & (ps["k"] == 3) & (ps["set"] == "test")]
    conv = []
    for _, row in feeders.iterrows():
        f = bases[row["cable_id"]]
        ev = evaluate(f, design_option(f, lib), f.design_runs, a)
        conv.append({"feasible": ev["feasible"], "capex": ev["capex_eur"]})
    conv = pd.DataFrame(conv)
    opt_capex = train[train["is_base"]]["opt_capex"].sum()
    three = pd.DataFrame([
        {"approach": "Conventional (engineer)", "feasible_%": 100 * conv["feasible"].mean(),
         "capex_index_eur": conv["capex"].sum(), "DT evaluations": 0},
        {"approach": "Exhaustive DT search", "feasible_%": 100.0, "capex_index_eur": opt_capex,
         "DT evaluations": int(train[train["is_base"]]["n_eval_exhaustive"].sum())},
        {"approach": f"AI-assisted ({best_kind.upper()}, k=3)", "feasible_%": 100.0,
         "capex_index_eur": opt_capex * (1 + base["cost_gap_pct"].fillna(0).mean() / 100),
         "DT evaluations": int(base["evaluations"].sum())},
    ])
    three.to_csv(OUT / "ai_three_approaches.csv", index=False)

    # robustness (RQ3): top-1 feasibility by load-change bin on the stress set
    st = ps[(ps["set"] == "stress") & (ps["model"] == best_kind) & (ps["k"] == 3)].copy()
    st["load_bin"] = pd.cut(st["k_load"] * (1 + st["margin"]), [0, 0.8, 1.0, 1.2, 1.4, 1.7, 3.0])
    rob = st.groupby("load_bin", observed=True).agg(
        scenarios=("top1_feasible", "size"), top1_feasible_pct=("top1_feasible", lambda s: 100 * s.mean()),
        fallback_pct=("fallback", lambda s: 100 * s.mean()), mean_cost_gap_pct=("cost_gap_pct", "mean")).reset_index()
    rob["load_bin"] = rob["load_bin"].astype(str)
    rob.to_csv(OUT / "ai_robustness_by_load.csv", index=False)

    # final model on all scenarios
    final = Recommender.fit(train, best_kind)
    final.save(MODELS / "cable_recommender.joblib")
    imp = None
    if hasattr(final.model, "feature_importances_"):
        imp = pd.Series(final.model.feature_importances_, index=final.features).sort_values(ascending=False)
        imp.rename("importance").to_csv(OUT / "ai_feature_importance.csv")

    fmt = lambda df: df.round(2).to_markdown(index=False)  # noqa: E731
    lines = [
        "# AI cable recommender -- results",
        "",
        f"Scenarios: {len(train)} training-distribution (incl. {feeders.shape[0]} real feeders), "
        f"{len(stress)} stress scenarios; labelled by the exhaustive DT search in {t_label:.0f} s.",
        f"Validation: {FOLDS}-fold GroupKFold by feeder family ({len(fam_id)} families of identical "
        "inputs): a test feeder and its twins are never in the training data.",
        "",
        "## Cross-validation (mean over folds)",
        fmt(res),
        "",
        f"## Three approaches on the {len(feeders)} real feeders (out-of-fold, {best_kind.upper()}, k = 3)",
        fmt(three),
        "",
        "## Robustness: stress scenarios by load factor (load change x future margin)",
        fmt(rob),
        "",
        "## Feature importance (final model)" if imp is not None else "",
        imp.round(3).to_frame("importance").to_markdown() if imp is not None else "",
    ]
    (OUT / "ai_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
