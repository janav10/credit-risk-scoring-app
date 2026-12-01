"""Generate a small SYNTHETIC dataset in the Home Credit file format.

Used by the tests and for a quick demo run without downloading from Kaggle.
The numbers it produces are NOT the project's results; real results come from
the Kaggle data (see README).

    python -m credit_risk.synthetic --n 5000 --out data/demo
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(out_dir: Path, n: int = 4000, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = np.arange(100001, 100001 + n)

    risk = rng.normal(0, 1, n)  # latent creditworthiness: higher = riskier
    ext = lambda: np.clip(0.5 - 0.15 * risk + rng.normal(0, 0.15, n), 0.01, 0.95)  # noqa: E731
    income = np.round(rng.lognormal(np.log(150_000), 0.5, n), -3)
    credit = np.round(income * rng.uniform(1.0, 6.0, n), -3)
    days_emp = np.where(rng.random(n) < 0.18, 365243, -rng.integers(100, 12000, n))
    p_default = 1 / (1 + np.exp(-(-2.6 + 0.9 * risk)))

    app = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": (rng.random(n) < p_default).astype(int),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M"], n, p=[0.65, 0.35]),
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n), "FLAG_OWN_REALTY": rng.choice(["Y", "N"], n),
        "CNT_CHILDREN": rng.integers(0, 4, n), "CNT_FAM_MEMBERS": rng.integers(1, 6, n).astype(float),
        "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit,
        "AMT_ANNUITY": np.round(credit / rng.uniform(10, 40, n), 1),
        "AMT_GOODS_PRICE": np.round(credit * rng.uniform(0.8, 1.0, n), -3),
        "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate", "Pensioner", "State servant"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education",
                                           "Incomplete higher", "Lower secondary"], n),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Civil marriage", "Separated"], n),
        "NAME_HOUSING_TYPE": rng.choice(["House / apartment", "With parents", "Rented apartment"], n),
        "REGION_POPULATION_RELATIVE": rng.uniform(0.001, 0.07, n),
        "DAYS_BIRTH": -rng.integers(21 * 365, 69 * 365, n),
        "DAYS_EMPLOYED": days_emp,
        "DAYS_REGISTRATION": -rng.integers(0, 20000, n).astype(float),
        "DAYS_ID_PUBLISH": -rng.integers(0, 7000, n),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.6, np.nan, rng.integers(0, 30, n)),
        "OCCUPATION_TYPE": np.where(rng.random(n) < 0.3, None, rng.choice(["Laborers", "Sales staff", "Core staff", "Managers"], n)),
        "REGION_RATING_CLIENT": rng.integers(1, 4, n),
        "REGION_RATING_CLIENT_W_CITY": rng.integers(1, 4, n),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "XNA", "Self-employed", "Medicine"], n),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.55, np.nan, ext()),
        "EXT_SOURCE_2": ext(),
        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, ext()),
        "DAYS_LAST_PHONE_CHANGE": -rng.integers(0, 3000, n).astype(float),
        "AMT_REQ_CREDIT_BUREAU_YEAR": rng.integers(0, 6, n).astype(float),
        "FLAG_DOCUMENT_3": rng.integers(0, 2, n),
    })
    app.to_csv(out_dir / "application_train.csv", index=False)

    rows = []
    for i, r in zip(ids, risk):
        for _ in range(rng.poisson(4)):
            rows.append({
                "SK_ID_CURR": i, "SK_ID_BUREAU": len(rows) + 5_000_000,
                "CREDIT_ACTIVE": rng.choice(["Active", "Closed", "Bad debt"], p=[0.35, 0.645 - 0.005, 0.01]),
                "DAYS_CREDIT": -int(rng.integers(1, 2900)),
                "CREDIT_DAY_OVERDUE": int(max(0, rng.normal(5 * r, 10))) if rng.random() < 0.1 else 0,
                "AMT_CREDIT_MAX_OVERDUE": max(0.0, rng.normal(2000 * r, 3000)),
                "CNT_CREDIT_PROLONG": int(rng.random() < 0.02),
                "AMT_CREDIT_SUM": float(rng.integers(20_000, 900_000)),
                "AMT_CREDIT_SUM_DEBT": float(rng.integers(0, 400_000)),
                "AMT_CREDIT_SUM_OVERDUE": 0.0, "CREDIT_TYPE": "Consumer credit",
            })
    pd.DataFrame(rows).to_csv(out_dir / "bureau.csv", index=False)

    prev, inst = [], []
    for i, r in zip(ids, risk):
        for _ in range(rng.poisson(3)):
            sk_prev = 1_000_000 + len(prev)
            amt = float(rng.integers(20_000, 500_000))
            status = rng.choice(["Approved", "Refused", "Canceled"], p=[0.62, 0.18 + 0.05 * np.tanh(r), 0.2 - 0.05 * np.tanh(r)])
            prev.append({"SK_ID_PREV": sk_prev, "SK_ID_CURR": i, "NAME_CONTRACT_STATUS": status,
                         "AMT_APPLICATION": amt, "AMT_CREDIT": amt * rng.uniform(0.9, 1.1),
                         "DAYS_DECISION": -int(rng.integers(1, 2900)), "CNT_PAYMENT": float(rng.choice([6, 12, 24, 36]))})
            if status != "Approved":
                continue
            for k in range(1, int(rng.integers(3, 12))):
                due = -int(rng.integers(30, 2500))
                late = max(0, int(rng.normal(3 * r, 6))) if rng.random() < 0.25 else 0
                inst.append({"SK_ID_PREV": sk_prev, "SK_ID_CURR": i, "NUM_INSTALMENT_VERSION": 1.0,
                             "NUM_INSTALMENT_NUMBER": k, "DAYS_INSTALMENT": float(due),
                             "DAYS_ENTRY_PAYMENT": float(due + late - int(rng.integers(0, 5))),
                             "AMT_INSTALMENT": 5000.0, "AMT_PAYMENT": 5000.0 if rng.random() > 0.05 + 0.03 * r else 2500.0})
    pd.DataFrame(prev).to_csv(out_dir / "previous_application.csv", index=False)
    pd.DataFrame(inst).to_csv(out_dir / "installments_payments.csv", index=False)
    return out_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--out", type=Path, default=Path("data/demo"))
    a = p.parse_args()
    print(f"Synthetic demo data written to {generate(a.out, a.n)}")
