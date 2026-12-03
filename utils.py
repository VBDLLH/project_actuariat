# utils.py - fonctions partagées entre le notebook et l'application Streamlit
import numpy as np
import pandas as pd

NUM_COLS = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "LogDensity", "AreaCode"]
CAT_COLS = ["VehBrand", "VehGas", "Region"]
FEATURES = NUM_COLS + CAT_COLS


def _num(s):
    return s.astype(str).astype(float)


def _txt(s):
    return s.astype(str).str.strip("'\" ")


def prepare_features(df):
    """Nettoie et transforme les variables brutes (mêmes règles à l'entraînement et en production)."""
    out = pd.DataFrame(index=df.index)
    out["VehPower"] = _num(df["VehPower"])
    out["VehAge"] = _num(df["VehAge"]).clip(upper=20)
    out["DrivAge"] = _num(df["DrivAge"]).clip(upper=90)
    out["BonusMalus"] = _num(df["BonusMalus"]).clip(upper=150)
    out["LogDensity"] = np.log(_num(df["Density"]).clip(lower=1))
    out["AreaCode"] = _txt(df["Area"]).map(lambda a: ord(a.upper()) - ord("A") + 1).astype(float)
    for c in CAT_COLS:
        out[c] = _txt(df[c])
    return out[FEATURES]
