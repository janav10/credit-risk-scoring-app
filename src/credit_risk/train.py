"""Train and evaluate the default-risk models.

    python -m credit_risk.train

1. Stratified 80/20 train/test split (the test set is never used for training or tuning).
2. Logistic regression baseline (impute, scale, one-hot).
3. LightGBM with early stopping on a validation slice of the training data.
4. ROC-AUC, PR-AUC, Gini and KS on the test set, plus default rate by risk tier.
5. Saves the LightGBM model + metadata for the Streamlit app, results and charts.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (CATEGORICAL, FEATURES_PATH, IMG_DIR, MODELS_DIR, RESULTS_DIR, TARGET, TIERS,
                     label, tier_for)
from .features import feature_columns

SEED = 42
LGB_PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=32, min_child_samples=100,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
    n_estimators=5000, random_state=SEED, verbose=-1,
)


def metrics(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    return {
        "roc_auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "ks": round(float(np.max(tpr - fpr)), 4),
    }


def train_logistic(X_tr, y_tr, num_cols):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                              OneHotEncoder(handle_unknown="ignore", min_frequency=50)), CATEGORICAL),
    ])
    model = make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
    X = X_tr.copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype(str)
    return model.fit(X, y_tr)


def predict_logistic(model, X):
    X = X.copy()
    X[CATEGORICAL] = X[CATEGORICAL].astype(str)
    return model.predict_proba(X)[:, 1]


def train_lgbm(X_tr, y_tr):
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=SEED)
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def tier_table(y, p) -> pd.DataFrame:
    tiers = pd.Series([tier_for(v) for v in p])
    df = pd.DataFrame({"tier": tiers, "default": np.asarray(y)})
    out = df.groupby("tier").agg(applicants=("default", "size"), defaults=("default", "sum"))
    out["share_of_applicants"] = (out.applicants / len(df)).round(3)
    out["default_rate"] = (out.defaults / out.applicants).round(4)
    out["share_of_all_defaults"] = (out.defaults / df.default.sum()).round(3)
    out = out.reindex([t[0] for t in TIERS]).fillna(0)   # a tier can be empty on small data
    out[["applicants", "defaults"]] = out[["applicants", "defaults"]].astype(int)
    return out.reset_index()


def save_charts(y, p_lr, p_lgb, importance: pd.DataFrame, tiers: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p, color in [("LightGBM", p_lgb, "#1F3A5F"), ("Logistic regression", p_lr, "#8D99AE")]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#ccc")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve: held-out test set", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(IMG_DIR / "roc_curve.png", dpi=150); plt.close(fig)

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([label(f) for f in top.feature], top.importance_gain_share, color="#2A9D8F")
    ax.set_xlabel("Share of total gain")
    ax.set_title("Top 15 features (LightGBM)", loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(IMG_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(tiers.tier, tiers.default_rate * 100, color=["#2A9D8F", "#E9C46A", "#C8553D"])
    for i, (r, s) in enumerate(zip(tiers.default_rate, tiers.share_of_applicants)):
        ax.text(i, r * 100 + 0.4, f"{r:.1%} default\n{s:.0%} of applicants", ha="center", fontsize=9)
    ax.set_ylabel("Actual default rate (%)")
    ax.set_ylim(0, max(float(tiers.default_rate.max()) * 100, 1.0) * 1.35)
    ax.set_title("Default rate by risk tier (test set)", loc="left", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(IMG_DIR / "risk_tiers.png", dpi=150); plt.close(fig)


def build_metadata(X: pd.DataFrame, features: list[str]) -> dict:
    """What the app needs to score a new applicant: feature order, categories and typical values."""
    defaults = {}
    for f in features:
        if f in CATEGORICAL:
            defaults[f] = str(X[f].mode(dropna=True).iloc[0])
        else:
            med = X[f].median()
            defaults[f] = None if pd.isna(med) else float(med)
    return {
        "features": features,
        "categorical": {c: [str(v) for v in X[c].cat.categories] for c in CATEGORICAL},
        "defaults": defaults,
        "tiers": TIERS,
    }


def main(features_path=FEATURES_PATH, models_dir=MODELS_DIR, results_dir=RESULTS_DIR, charts: bool = True) -> dict:
    t0 = time.time()
    df = pd.read_parquet(features_path)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    features = feature_columns(df)
    num_cols = [f for f in features if f not in CATEGORICAL]
    X, y = df[features], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"{len(features)} features | train {len(X_tr):,} | test {len(X_te):,} | default rate {y.mean():.2%}")

    lr = train_logistic(X_tr, y_tr, num_cols)
    p_lr = predict_logistic(lr, X_te)
    gbm = train_lgbm(X_tr, y_tr)
    p_lgb = gbm.predict_proba(X_te)[:, 1]

    results = {
        "n_features": len(features),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "default_rate": round(float(y.mean()), 4),
        "logistic_regression": metrics(y_te, p_lr),
        "lightgbm": metrics(y_te, p_lgb) | {"trees": int(gbm.best_iteration_ or LGB_PARAMS["n_estimators"])},
    }
    gain = gbm.booster_.feature_importance(importance_type="gain")
    importance = pd.DataFrame({"feature": features, "label": [label(f) for f in features],
                               "importance_gain_share": (gain / gain.sum()).round(4)})
    importance = importance.sort_values("importance_gain_share", ascending=False)
    tiers = tier_table(y_te, p_lgb)

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame([{"model": "Logistic regression", **results["logistic_regression"]},
                  {"model": "LightGBM", **results["lightgbm"]}]).to_csv(results_dir / "model_comparison.csv", index=False)
    importance.to_csv(results_dir / "feature_importance.csv", index=False)
    tiers.to_csv(results_dir / "risk_tiers.csv", index=False)

    models_dir.mkdir(parents=True, exist_ok=True)
    gbm.booster_.save_model(str(models_dir / "lgbm_model.txt"))
    (models_dir / "metadata.json").write_text(json.dumps(build_metadata(X_tr, features), indent=1))
    if charts:
        save_charts(y_te, p_lr, p_lgb, importance, tiers)

    print(json.dumps({k: results[k] for k in ("logistic_regression", "lightgbm")}, indent=2))
    print(tiers.to_string(index=False))
    print(f"Done in {time.time() - t0:.0f}s. Results in {results_dir}, model in {models_dir}")
    return results


if __name__ == "__main__":
    main()
