from __future__ import annotations

import pandas as pd


def predict_proba(model, features_row: pd.DataFrame) -> float:
    proba = model.predict_proba(features_row)[:, 1]
    return float(proba[0])
