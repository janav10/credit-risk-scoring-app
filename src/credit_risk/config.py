"""Paths, feature lists, risk tiers and plain-English feature labels."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
FEATURES_PATH = ROOT / "data" / "features.parquet"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
IMG_DIR = ROOT / "docs" / "images"

# Home Credit files used (download from Kaggle into data/raw/)
REQUIRED_FILES = [
    "application_train.csv",
    "bureau.csv",
    "previous_application.csv",
    "installments_payments.csv",
]

ID_COL, TARGET = "SK_ID_CURR", "TARGET"

# Gender and marital status are deliberately left out: US fair-lending law (ECOA)
# prohibits using them in credit decisions, so a usable model shouldn't learn from them.
CATEGORICAL = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
]

# Risk tiers on predicted default probability (portfolio average default rate is ~8%).
TIERS = [("Low", 0.0, 0.05), ("Medium", 0.05, 0.15), ("High", 0.15, 1.01)]


def tier_for(p: float) -> str:
    for name, lo, hi in TIERS:
        if lo <= p < hi:
            return name
    return "High"


# Readable names for the app and charts. Features not listed fall back to their column name.
LABELS = {
    "EXT_SOURCE_1": "External credit score 1",
    "EXT_SOURCE_2": "External credit score 2",
    "EXT_SOURCE_3": "External credit score 3",
    "EXT_SOURCE_MEAN": "Average external credit score",
    "EXT_SOURCE_MIN": "Lowest external credit score",
    "EXT_SOURCE_STD": "Spread of external credit scores",
    "AGE_YEARS": "Age (years)",
    "EMPLOYED_YEARS": "Years employed",
    "EMPLOYED_TO_AGE": "Share of life employed",
    "AMT_INCOME_TOTAL": "Annual income",
    "AMT_CREDIT": "Loan amount",
    "AMT_ANNUITY": "Annual loan payment",
    "AMT_GOODS_PRICE": "Price of goods financed",
    "CREDIT_TO_INCOME": "Loan amount / income",
    "ANNUITY_TO_INCOME": "Loan payment / income",
    "PAYMENT_RATE": "Payment rate (annuity / loan)",
    "GOODS_TO_CREDIT": "Goods price / loan amount",
    "INCOME_PER_PERSON": "Income per family member",
    "DAYS_EMPLOYED_ANOM": "Not in employment (pensioner flag)",
    "REGION_RATING_CLIENT_W_CITY": "Region risk rating (with city)",
    "REGION_RATING_CLIENT": "Region risk rating",
    "DAYS_ID_PUBLISH": "Days since ID document changed",
    "DAYS_REGISTRATION": "Days since registration changed",
    "DAYS_LAST_PHONE_CHANGE": "Days since phone changed",
    "OWN_CAR_AGE": "Age of car",
    "BUREAU_LOAN_COUNT": "Credit bureau: number of loans",
    "BUREAU_ACTIVE_COUNT": "Credit bureau: active loans",
    "BUREAU_ACTIVE_SHARE": "Credit bureau: share of loans active",
    "BUREAU_BAD_DEBT_COUNT": "Credit bureau: bad-debt loans",
    "BUREAU_DAYS_CREDIT_MAX": "Credit bureau: days since most recent loan",
    "BUREAU_DAYS_CREDIT_MEAN": "Credit bureau: average loan age",
    "BUREAU_DEBT_TOTAL": "Credit bureau: total outstanding debt",
    "BUREAU_DEBT_TO_CREDIT": "Credit bureau: debt / credit limit",
    "BUREAU_DEBT_TO_INCOME": "Credit bureau: debt / income",
    "BUREAU_OVERDUE_TOTAL": "Credit bureau: amount overdue",
    "BUREAU_MAX_OVERDUE": "Credit bureau: largest amount ever overdue",
    "BUREAU_DAY_OVERDUE_MAX": "Credit bureau: most days overdue now",
    "BUREAU_PROLONG_TOTAL": "Credit bureau: loan extensions",
    "BUREAU_CREDIT_SUM_TOTAL": "Credit bureau: total credit",
    "PREV_APP_COUNT": "Previous applications",
    "PREV_APPROVED_COUNT": "Previous applications approved",
    "PREV_REFUSED_COUNT": "Previous applications refused",
    "PREV_REFUSED_SHARE": "Share of previous applications refused",
    "PREV_AMT_CREDIT_MEAN": "Average previous loan amount",
    "PREV_APP_TO_CREDIT_MEAN": "Previous: amount asked / amount granted",
    "PREV_DAYS_DECISION_MAX": "Days since last previous application",
    "PREV_CNT_PAYMENT_MEAN": "Previous loans: average term (payments)",
    "INST_COUNT": "Past installments due",
    "INST_LATE_SHARE": "Share of installments paid late",
    "INST_DAYS_LATE_MEAN": "Average days late per installment",
    "INST_DAYS_LATE_MAX": "Most days late on an installment",
    "INST_UNDERPAID_SHARE": "Share of installments underpaid",
    "INST_PAYMENT_RATIO_MEAN": "Average share of installment paid",
    "INST_RECENT_LATE_SHARE": "Share paid late in the last year",
    "INST_MISSED_COUNT": "Installments with no payment",
}


def label(feature: str) -> str:
    return LABELS.get(feature, feature.replace("_", " ").title())
