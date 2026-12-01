"""Score one applicant with the saved LightGBM model and explain the result.

Explanations use LightGBM's built-in SHAP values (pred_contrib=True): each
feature's push up or down on the log-odds of default for this applicant.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import MODELS_DIR, label, tier_for


@dataclass
class Score:
    probability: float
    tier: str
    increases_risk: list[tuple[str, float]]   # (feature label, contribution)
    decreases_risk: list[tuple[str, float]]


def _ratio(a, b):
    try:
        return None if a is None or b in (None, 0) else float(a) / float(b)
    except (TypeError, ValueError):
        return None


def derive_features(a: dict) -> dict:
    """Recompute derived features exactly as features.sql does, from the raw inputs."""
    a = dict(a)
    ext = [a.get(k) for k in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")]
    ext = [float(v) for v in ext if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if ext:
        a["EXT_SOURCE_MEAN"] = float(np.mean(ext))
        a["EXT_SOURCE_MIN"] = float(np.min(ext))
        a["EXT_SOURCE_STD"] = float(np.std(ext, ddof=1)) if len(ext) > 1 else None
    a["CREDIT_TO_INCOME"] = _ratio(a.get("AMT_CREDIT"), a.get("AMT_INCOME_TOTAL"))
    a["ANNUITY_TO_INCOME"] = _ratio(a.get("AMT_ANNUITY"), a.get("AMT_INCOME_TOTAL"))
    a["PAYMENT_RATE"] = _ratio(a.get("AMT_ANNUITY"), a.get("AMT_CREDIT"))
    a["GOODS_TO_CREDIT"] = _ratio(a.get("AMT_GOODS_PRICE"), a.get("AMT_CREDIT"))
    a["INCOME_PER_PERSON"] = _ratio(a.get("AMT_INCOME_TOTAL"), a.get("CNT_FAM_MEMBERS"))
    a["EMPLOYED_TO_AGE"] = _ratio(a.get("EMPLOYED_YEARS"), a.get("AGE_YEARS"))
    a["BUREAU_DEBT_TO_INCOME"] = _ratio(a.get("BUREAU_DEBT_TOTAL"), a.get("AMT_INCOME_TOTAL"))
    a["BUREAU_ACTIVE_SHARE"] = _ratio(a.get("BUREAU_ACTIVE_COUNT"), a.get("BUREAU_LOAN_COUNT"))
    a["PREV_REFUSED_SHARE"] = _ratio(a.get("PREV_REFUSED_COUNT"), a.get("PREV_APP_COUNT"))
    return {k: v for k, v in a.items() if v is not None}


class Scorer:
    def __init__(self, models_dir: Path = MODELS_DIR):
        self.booster = lgb.Booster(model_file=str(models_dir / "lgbm_model.txt"))
        self.meta = json.loads((models_dir / "metadata.json").read_text())
        self.features = self.meta["features"]

    def to_frame(self, applicant: dict) -> pd.DataFrame:
        """Fill anything not supplied with typical values, then apply the training categories."""
        derived = derive_features({**self.meta["defaults"], **applicant})
        row = {f: derived.get(f) for f in self.features}
        X = pd.DataFrame([row], columns=self.features)
        for c, cats in self.meta["categorical"].items():
            X[c] = pd.Categorical(X[c].astype(str), categories=cats)
        for c in self.features:
            if c not in self.meta["categorical"]:
                X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
        return X

    def score(self, applicant: dict, top_n: int = 4) -> Score:
        X = self.to_frame(applicant)
        p = float(self.booster.predict(X)[0])
        contrib = self.booster.predict(X, pred_contrib=True)[0][:-1]   # last value is the bias
        order = np.argsort(contrib)
        up = [(label(self.features[i]), float(contrib[i])) for i in order[::-1][:top_n] if contrib[i] > 0]
        down = [(label(self.features[i]), float(contrib[i])) for i in order[:top_n] if contrib[i] < 0]
        return Score(probability=p, tier=tier_for(p), increases_risk=up, decreases_risk=down)
