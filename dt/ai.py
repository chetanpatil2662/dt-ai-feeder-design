"""AI cable recommender + AI-assisted design loop (thesis 3.2, 4.7, 4.8).

AI proposes:   a classifier ranks the cable options (runs x size, conductor)
               for a feeder from its design inputs.
DT verifies:   the k highest-ranked options are checked with the physics
               engine (`sizing.evaluate`); the cheapest feasible one is kept.
Fallback:      if none of the k proposals passes, the full exhaustive DT
               search runs, so an AI error can never produce an unsafe cable.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from .config import Assumptions
from .sizing import FeederInput, candidates, evaluate, search_feeder

FEATURES = ["I_run", "I_start", "L_m", "pf", "pf_start", "derating", "ground", "dol", "vfd", "cores", "cu",
            "vd_limit", "vd_start_limit", "t_clear", "acb", "I_req", "IL_run", "IL_start"]


def make_model(kind: str = "rf"):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=0,
                                      class_weight=None)
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, early_stopping=False, l2_regularization=1.0,
                                              max_leaf_nodes=15, min_samples_leaf=5,
                                              random_state=0)
    raise ValueError(kind)


def parse_label(lbl: str) -> tuple[int, float, str]:
    runs, rest = lbl.split("x", 1)
    area, cond = rest.split()
    return int(runs), float(area), cond


@dataclass
class Recommender:
    model: object
    kind: str
    features: list

    @classmethod
    def fit(cls, scen: pd.DataFrame, kind: str = "rf") -> Recommender:
        d = scen[scen["label"] != "none"]
        m = make_model(kind).fit(d[FEATURES].values, d["label"].values)
        return cls(m, kind, FEATURES)

    def proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.features].values)

    def ranked(self, feats: dict, f: FeederInput, lib: pd.DataFrame, a: Assumptions,
               p: np.ndarray | None = None) -> list[tuple[str, float]]:
        """All classes ranked by probability, only options that exist for this feeder."""
        if p is None:
            p = self.model.predict_proba(np.array([[feats[c] for c in self.features]]))[0]
        cand = candidates(f, lib, a)
        valid = {(c, ar) for c, ar in zip(cand["conductor"], cand["area_mm2"], strict=False)}
        out = []
        for i in np.argsort(-p):
            runs, area, cond = parse_label(self.model.classes_[i])
            if (cond, area) in valid and runs <= a.max_runs:
                out.append((self.model.classes_[i], float(p[i])))
        return out

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> Recommender:
        return joblib.load(path)


def evaluate_label(f: FeederInput, lbl: str, lib: pd.DataFrame, a: Assumptions, ik_kA=None) -> dict:
    runs, area, cond = parse_label(lbl)
    opt = lib[(lib["conductor"] == cond) & (lib["area_mm2"] == area)].iloc[0]
    return evaluate(f, opt, runs, a, ik_kA)


def ai_assisted(rec: Recommender, feats: dict, f: FeederInput, lib: pd.DataFrame, a: Assumptions,
                k: int = 3, ik_kA=None, p: np.ndarray | None = None) -> dict:
    """AI proposes k options, DT verifies them, exhaustive search only as fallback."""
    ranked = rec.ranked(feats, f, lib, a, p)
    proposals = []
    for lbl, p in ranked[:k]:
        ev = evaluate_label(f, lbl, lib, a, ik_kA)
        proposals.append({"label": lbl, "prob": p, **ev})
    key = "toc_eur" if a.objective == "toc" else "capex_eur"
    feas = [x for x in proposals if x["feasible"]]
    top1 = proposals[0] if proposals else None
    if feas:
        best = min(feas, key=lambda x: (x[key], x["runs"]))
        return {"best": best, "proposals": proposals, "evaluations": len(proposals), "fallback": False,
                "top1": top1}
    best, n, _ = search_feeder(f, lib, a, ik_kA)
    return {"best": best, "proposals": proposals, "evaluations": len(proposals) + n, "fallback": True,
            "top1": top1}
