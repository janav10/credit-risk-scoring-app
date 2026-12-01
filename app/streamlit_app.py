"""Interactive credit risk scoring app.

    streamlit run app/streamlit_app.py

Needs a trained model in models/ (run `python -m credit_risk` first).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.config import MODELS_DIR, RESULTS_DIR, TIERS  # noqa: E402

st.set_page_config(page_title="Credit Risk Scoring", layout="wide")
st.title("Credit Risk Scoring")
st.caption("Predicts the probability that a loan applicant defaults, assigns a risk tier and explains "
           "the main factors behind the score. LightGBM model trained on the Home Credit dataset.")

if not (MODELS_DIR / "lgbm_model.txt").exists():
    st.error("No trained model found. Run `python -m credit_risk` first (see README).")
    st.stop()


@st.cache_resource
def load_scorer():
    from credit_risk.scoring import Scorer
    return Scorer(MODELS_DIR)


scorer = load_scorer()
cats = scorer.meta["categorical"]
TIER_COLOR = {"Low": "#2A9D8F", "Medium": "#E9C46A", "High": "#C8553D"}

tab_score, tab_model = st.tabs(["Score an applicant", "Model performance"])

with tab_score:
    with st.form("applicant"):
        st.subheader("Applicant")
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 75, 38)
        pensioner = c1.checkbox("Pensioner / not employed")
        employed = c1.number_input("Years employed", 0.0, 50.0, 5.0, disabled=pensioner)
        income = c2.number_input("Annual income", 10_000, 5_000_000, 150_000, step=5_000)
        family = c2.number_input("Family members", 1, 12, 2)
        children = c2.number_input("Children", 0, 10, 0)
        edu = c3.selectbox("Education", cats["NAME_EDUCATION_TYPE"],
                           index=cats["NAME_EDUCATION_TYPE"].index(scorer.meta["defaults"]["NAME_EDUCATION_TYPE"]))
        inc_type = c3.selectbox("Income type", cats["NAME_INCOME_TYPE"],
                                index=cats["NAME_INCOME_TYPE"].index(scorer.meta["defaults"]["NAME_INCOME_TYPE"]))
        housing = c3.selectbox("Housing", cats["NAME_HOUSING_TYPE"],
                               index=cats["NAME_HOUSING_TYPE"].index(scorer.meta["defaults"]["NAME_HOUSING_TYPE"]))

        st.subheader("Loan requested")
        l1, l2, l3 = st.columns(3)
        credit = l1.number_input("Loan amount", 10_000, 5_000_000, 500_000, step=10_000)
        annuity = l2.number_input("Annual loan payment", 1_000, 500_000, 25_000, step=1_000)
        goods = l3.number_input("Price of goods financed", 0, 5_000_000, 450_000, step=10_000)

        st.subheader("Credit history")
        h1, h2, h3 = st.columns(3)
        ext2 = h1.slider("External credit score 2 (0 = worst, 1 = best)", 0.0, 1.0, 0.55, 0.01)
        ext3 = h1.slider("External credit score 3", 0.0, 1.0, 0.50, 0.01)
        b_loans = h2.number_input("Credit bureau: number of loans", 0, 50, 4)
        b_active = h2.number_input("Credit bureau: active loans", 0, 50, 1)
        b_debt = h2.number_input("Credit bureau: total outstanding debt", 0, 10_000_000, 100_000, step=10_000)
        prev_apps = h3.number_input("Previous applications with us", 0, 50, 3)
        prev_refused = h3.number_input("...of which refused", 0, 50, 0)
        late_share = h3.slider("Share of past installments paid late", 0.0, 1.0, 0.05, 0.01)

        submitted = st.form_submit_button("Score applicant", type="primary")

    if submitted:
        applicant = {
            "AGE_YEARS": age, "EMPLOYED_YEARS": None if pensioner else employed,
            "DAYS_EMPLOYED_ANOM": 1.0 if pensioner else 0.0,
            "AMT_INCOME_TOTAL": income, "CNT_FAM_MEMBERS": family, "CNT_CHILDREN": children,
            "NAME_EDUCATION_TYPE": edu, "NAME_INCOME_TYPE": inc_type, "NAME_HOUSING_TYPE": housing,
            "AMT_CREDIT": credit, "AMT_ANNUITY": annuity, "AMT_GOODS_PRICE": goods,
            "EXT_SOURCE_1": None, "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
            "BUREAU_LOAN_COUNT": b_loans, "BUREAU_ACTIVE_COUNT": min(b_active, b_loans),
            "BUREAU_DEBT_TOTAL": b_debt,
            "PREV_APP_COUNT": prev_apps, "PREV_REFUSED_COUNT": min(prev_refused, prev_apps),
            "INST_LATE_SHARE": late_share,
        }
        if prev_apps == 0:
            applicant["PREV_REFUSED_SHARE"] = 0.0
        result = scorer.score(applicant)

        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Probability of default", f"{result.probability:.1%}")
            st.markdown(f"<div style='font-size:28px;font-weight:600;color:{TIER_COLOR[result.tier]}'>"
                        f"{result.tier} risk</div>", unsafe_allow_html=True)
            st.caption(" · ".join(f"{n}: {lo:.0%}–{min(hi, 1):.0%}" for n, lo, hi in TIERS))
        with m2:
            factors = pd.DataFrame(result.increases_risk + result.decreases_risk, columns=["Factor", "Impact"])
            factors["Direction"] = factors.Impact.map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
            st.markdown("**Top factors behind this score**")
            st.bar_chart(factors.set_index("Factor")["Impact"], horizontal=True, color="#1F3A5F")
            st.caption("Impact = each factor's contribution to the log-odds of default (SHAP values).")
        st.info("Fields not shown in the form use typical values from the training data.")

with tab_model:
    metrics_path = RESULTS_DIR / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.dataframe(pd.read_csv(RESULTS_DIR / "model_comparison.csv"), width="stretch", hide_index=True)
        st.dataframe(pd.read_csv(RESULTS_DIR / "risk_tiers.csv"), width="stretch", hide_index=True)
        for img in ("roc_curve.png", "risk_tiers.png", "feature_importance.png"):
            path = ROOT / "docs" / "images" / img
            if path.exists():
                st.image(str(path))
    else:
        st.info("Model results appear here after training.")
