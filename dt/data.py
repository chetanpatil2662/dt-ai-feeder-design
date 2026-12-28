"""Load the anonymised plant data (data/*.csv)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEMO_DIR = ROOT / "demo_data"


def use_demo_data_if_missing() -> bool:
    """Switch to the synthetic demo plant when the confidential case data are not present.

    Only the Streamlit app calls this, so the thesis scripts never run on demo data by accident.
    """
    global DATA_DIR
    if not (ROOT / "data" / "plant_x_feeders.csv").exists():
        DATA_DIR = DEMO_DIR
    return DATA_DIR == DEMO_DIR


def load_feeders(system: str | None = "415V_AC_3ph") -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "plant_x_feeders.csv")
    if system:
        df = df[df["system"] == system]
    df = df.copy()
    # Data issue 8: C-060 is entered as "4 mm2 AL", but Al cables start at 25 mm2
    # and the resistance used (5.88 ohm/km) is the copper value -> treat as Cu.
    bad = (df["conductor"] == "AL") & (df["size_mm2"] < 25)
    df["data_note"] = ""
    df.loc[bad, "data_note"] = "conductor AL<25 mm2 in source, Cu resistance used -> treated as CU"
    df.loc[bad, "conductor"] = "CU"
    return df.reset_index(drop=True)


def load_loads() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "plant_x_loads.csv")


def load_library(three_phase_only: bool = True) -> pd.DataFrame:
    """Vendor A cable library, only rows with ampacity and impedance.

    The case data uses 3-core values for both 3C and 3.5C cables, so the
    Digital Twin does the same (cores 3 and 3.5 -> 3C table rows).
    """
    lib = pd.read_csv(DATA_DIR / "vendor_a_cable_library.csv")
    lib = lib.dropna(subset=["ampacity_ground_A", "ampacity_air_A", "R_ohm_per_km_90C"])
    if three_phase_only:
        lib = lib[lib["cores"] == 3.0]
    lib = lib.copy()
    lib["X_ohm_per_km"] = lib["X_ohm_per_km"].fillna(0.08)
    return lib.sort_values(["conductor", "area_mm2"]).reset_index(drop=True)
