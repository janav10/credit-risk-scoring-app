"""End-to-end tests on a small synthetic dataset in the Home Credit format (no Kaggle download needed)."""
import json

import numpy as np
import pandas as pd
import pytest

from credit_risk import features, train
from credit_risk.config import CATEGORICAL, tier_for
from credit_risk.scoring import Scorer, derive_features
from credit_risk.synthetic import generate


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("hc")
    raw = generate(root / "raw", n=3000, seed=1)
    df = features.main(raw, root / "features.parquet")
    results = train.main(root / "features.parquet", root / "models", root / "results", charts=False)
    return root, df, results


def test_feature_table(built):
    _, df, _ = built
    feats = features.feature_columns(df)
    assert len(feats) >= 50
    assert df["SK_ID_CURR"].is_unique
    assert "CODE_GENDER" not in df and "NAME_FAMILY_STATUS" not in df   # fair-lending exclusions
    assert all(str(df[c].dtype) == "category" for c in CATEGORICAL)
    assert all(df[c].dtype == "float64" for c in feats if c not in CATEGORICAL)


def test_employment_placeholder_handled(built):
    _, df, _ = built
    anom = df[df.DAYS_EMPLOYED_ANOM == 1]
    assert len(anom) > 0 and anom.EMPLOYED_YEARS.isna().all()
    assert df.EMPLOYED_YEARS.max() < 60


def test_ratios_and_shares_valid(built):
    _, df, _ = built
    for c in ("INST_LATE_SHARE", "PREV_REFUSED_SHARE", "BUREAU_ACTIVE_SHARE"):
        s = df[c].dropna()
        assert ((s >= 0) & (s <= 1)).all(), c
    assert (df.EXT_SOURCE_MIN <= df.EXT_SOURCE_MEAN + 1e-9).all()


def test_derive_features_matches_sql(built):
    _, df, _ = built
    for _, row in df.sample(25, random_state=0).iterrows():
        d = derive_features(row.to_dict())
        for col in ("EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "CREDIT_TO_INCOME", "PAYMENT_RATE",
                    "BUREAU_DEBT_TO_INCOME", "PREV_REFUSED_SHARE", "EMPLOYED_TO_AGE"):
            if pd.notna(row[col]):
                assert d[col] == pytest.approx(row[col], rel=1e-9), col


def test_training_outputs(built):
    root, _, results = built
    for m in ("logistic_regression", "lightgbm"):
        assert 0.5 < results[m]["roc_auc"] <= 1.0
        assert results[m]["gini"] == pytest.approx(2 * results[m]["roc_auc"] - 1, abs=1e-3)
    assert (root / "models" / "lgbm_model.txt").exists()
    meta = json.loads((root / "models" / "metadata.json").read_text())
    assert len(meta["features"]) == results["n_features"]
    tiers = pd.read_csv(root / "results" / "risk_tiers.csv")
    assert tiers.applicants.sum() == results["n_test"]


def test_scorer_explains_and_ranks(built):
    root, _, _ = built
    s = Scorer(root / "models")
    risky = s.score({"EXT_SOURCE_1": 0.05, "EXT_SOURCE_2": 0.05, "EXT_SOURCE_3": 0.05, "INST_LATE_SHARE": 0.6})
    safe = s.score({"EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.9, "EXT_SOURCE_3": 0.9, "INST_LATE_SHARE": 0.0})
    assert 0 < safe.probability < risky.probability < 1
    assert risky.tier in ("Low", "Medium", "High")
    assert all(v > 0 for _, v in risky.increases_risk)
    assert all(v < 0 for _, v in safe.decreases_risk)


def test_tier_boundaries():
    assert tier_for(0.01) == "Low"
    assert tier_for(0.05) == "Medium"
    assert tier_for(0.149) == "Medium"
    assert tier_for(0.5) == "High"
    assert tier_for(np.float64(0.99)) == "High"


def test_missing_data_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        features.check_raw_files(tmp_path)
