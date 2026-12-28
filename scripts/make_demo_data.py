"""Create the synthetic demo plant in demo_data/ (used by the public Streamlit app).

The demo plant is fictional. Loads, lengths and boards are drawn from generic ranges with a fixed
random seed, and the cable library follows textbook formulas (conductor resistivity, power-law
ampacity). Nothing is read from or fitted to the confidential case data, so the results of the
demo differ from the results of the thesis.

Run:  .venv/bin/python scripts/make_demo_data.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dt.config import Assumptions  # noqa: E402
from dt.sizing import search_feeder, to_input  # noqa: E402

OUT = ROOT / "demo_data"
SQRT3 = math.sqrt(3.0)
CU_SIZES = [2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95]
AL_SIZES = [25, 35, 50, 70, 95, 120, 150, 185, 240, 300, 400]
MOTORS_KW = [5.5, 7.5, 11, 15, 18.5, 22, 30, 37, 45, 55, 75, 90, 110]


def cable_library() -> pd.DataFrame:
    """Generic three-core XLPE cables: R at 90 degC from resistivity, ampacity as c * A^0.6."""
    rows = []
    for cond, sizes, rho20, alpha, c_ground, c_air in (
        ("CU", CU_SIZES, 18.0, 0.00393, 19.5, 17.5),
        ("AL", AL_SIZES, 29.5, 0.00403, 14.5, 13.5),
    ):
        for area in sizes:
            r20 = rho20 / area
            rows.append(
                {
                    "size_code": f"3Cx{area:g}",
                    "cores": 3.0,
                    "area_mm2": area,
                    "conductor": cond,
                    "ampacity_ground_A": round(c_ground * area**0.60),
                    "ampacity_air_A": round(c_air * area**0.63),
                    "R_ohm_per_km_90C": round(r20 * (1 + alpha * 70), 4),
                    "X_ohm_per_km": round(0.070 + 0.030 / math.sqrt(area), 4),
                }
            )
    return pd.DataFrame(rows)


def feeders_and_loads(lib: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    feeders, loads = [], []

    def add(frm, to, text, category, kind, kw, length, eff, pf, install, vd_limit, duty="C"):
        flc_sheet = kw * 1000 / (SQRT3 * 415 * pf)  # typical slip: efficiency left out
        flc = flc_sheet / eff
        dol = kind == "DOL"
        feeders.append(
            {
                "cable_id": f"D-{len(feeders) + 1:03d}",
                "from_tag": frm,
                "to_tag": to,
                "to_description": text,
                "to_category": category,
                "system": "415V_AC_3ph",
                "feeder_type": kind,
                "P_kW": kw,
                "voltage_V": 415.0,
                "efficiency": eff,
                "pf": pf,
                "pf_start": 0.3,
                "FLC_sheet_A": round(flc_sheet, 2),
                "FLC_corrected_A": round(flc, 2),
                "Ist_sheet_A": round(flc_sheet * 6.5, 2) if dol else 0.0,
                "derating_factor": 0.55 if install == "GROUND" else 0.70,
                "installation": install,
                "length_m": float(length),
                "length_with_margin_m": round(length * 1.1, 1),
                "cores": 3.0,
                "vd_run_limit_pct": vd_limit,
                "vd_start_limit_pct": 15.0 if dol else 0.0,
            }
        )
        if category not in {"BOARD", "LTR"}:
            loads.append({"load_id": f"DL-{len(loads) + 1:03d}", "tag": to, "board": frm, "duty": duty})

    # sub-boards and their incomers
    add("PMCC-1", "MCC-1", "Motor control centre", "BOARD", "POWER", 220.0, 60, 1.0, 0.85, "AIR", 2.0)
    add("PMCC-1", "ASB-1", "Auxiliary switchboard", "BOARD", "POWER", 120.0, 90, 1.0, 0.85, "AIR", 2.0)
    add("PMCC-3", "LTR-1", "Lighting transformer", "LTR", "POWER", 90.0, 70, 1.0, 0.90, "AIR", 2.0)
    add("LTR-1", "LDB-1", "Lighting distribution board", "BOARD", "POWER", 80.0, 40, 1.0, 0.90, "AIR", 1.5)

    # motors: duty / standby pairs and single drives
    names = ["Feed pump", "Cooling water pump", "Air blower", "Transfer pump", "Fan", "Mixer"]
    boards = ["PMCC-1", "PMCC-3", "EPMCC-1", "MCC-1"]
    for i in range(12):
        board = boards[i % 4]
        kw = float(rng.choice(MOTORS_KW[:7] if board == "MCC-1" else MOTORS_KW[4:]))
        eff = round(0.88 + 0.06 * min(kw, 100) / 100, 3)
        length = int(rng.integers(8, 30)) * 10
        install = "GROUND" if rng.random() < 0.7 else "AIR"
        for suffix, duty in (("A", "C"), ("B", "S")) if i % 2 == 0 else (("", "C"),):
            add(
                board, f"M-{i + 1:02d}{suffix}", names[i % 6], "M", "DOL", kw, length, eff,
                round(0.80 + 0.08 * min(kw, 100) / 100, 2), install, 5.0, duty,
            )  # fmt: skip
    # drives with frequency converter
    for i in range(2):
        kw, length = float(rng.choice([45, 75, 90])), int(rng.integers(6, 15)) * 10
        add("PMCC-1", f"VFD-{i + 1}", "Frequency converter", "BOARD", "VFD", kw, 30, 0.96, 0.90, "AIR", 1.5)
        add(f"VFD-{i + 1}", f"M-{i + 21}", "Compressor drive", "M", "VFD", kw, length, 0.93, 0.86, "AIR", 4.0)
    # power consumers
    for i, board in enumerate(["PMCC-1", "PMCC-3", "EPMCC-1", "ASB-1", "ASB-1", "MCC-1", "PMCC-3", "EPMCC-1"]):
        kw = float(rng.choice([15, 25, 40, 60] if board in {"ASB-1", "MCC-1"} else [60, 90, 130, 180]))
        text = ["Heater", "Package unit", "Socket board", "HVAC unit"][i % 4]
        install = "GROUND" if i % 2 else "AIR"
        add(board, f"PU-{i + 1:02d}", text, "PU", "POWER", kw, int(rng.integers(5, 25)) * 10, 1.0, 0.85, install, 5.0)
    # lighting circuits
    for i in range(8):
        kw, length = float(rng.choice([4, 6, 8, 10])), int(rng.integers(8, 28)) * 10
        add("LDB-1", f"LP-{i + 1:02d}", "Lighting panel", "L", "POWER", kw, length, 1.0, 0.90, "GROUND", 4.0)

    df = pd.DataFrame(feeders)

    # "conventional" design: cheapest cable for the sheet currents, sometimes one size larger
    a = Assumptions()
    sizes = {"CU": CU_SIZES, "AL": AL_SIZES}
    design = []
    for _, r in df.iterrows():
        cond = "CU" if r["FLC_sheet_A"] < 45 else "AL"
        row = r.copy()
        row["FLC_corrected_A"] = r["FLC_sheet_A"]
        row["conductor"], row["size_mm2"], row["runs"] = cond, sizes[cond][0], 1
        best, _, _ = search_feeder(to_input(row, a), lib, a)
        if best is None:
            raise SystemExit(f"no feasible cable for {r['cable_id']}")
        area = best["area_mm2"]
        if rng.random() < 0.30:
            area = sizes[cond][min(sizes[cond].index(area) + 1, len(sizes[cond]) - 1)]
        design.append({"runs": float(best["runs"]), "size_mm2": area, "conductor": cond})
    return pd.concat([df, pd.DataFrame(design)], axis=1), pd.DataFrame(loads)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lib = cable_library()
    feeders, loads = feeders_and_loads(lib)
    lib.to_csv(OUT / "vendor_a_cable_library.csv", index=False)
    feeders.to_csv(OUT / "plant_x_feeders.csv", index=False)
    loads.to_csv(OUT / "plant_x_loads.csv", index=False)
    print(f"{len(feeders)} synthetic feeders, {len(loads)} loads, {len(lib)} cable types -> {OUT}")


if __name__ == "__main__":
    main()
