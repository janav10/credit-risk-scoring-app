# Credit Risk Scoring Model & Interactive Risk App

**Python · DuckDB SQL · LightGBM · scikit-learn · Streamlit**

Predicts the probability that a loan applicant will **default**, assigns a **Low / Medium / High risk tier**, and explains the **top factors** behind each score, wrapped in a Streamlit app a lending team can use.

It's built on the **[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)** dataset: 307,511 real loan applicants with their credit bureau history, previous applications and 13M+ installment payment records.

---

## What's in the model

**68 features** engineered in DuckDB SQL ([`features.sql`](src/credit_risk/features.sql)) from four tables:

| Source | Examples | Count |
|---|---|---:|
| Application | income, loan amount, annuity, age, years employed, external credit scores, loan-to-income, payment rate | 38 |
| Credit bureau | loans, active share, bad debt, total debt, debt-to-income, largest overdue amount | 14 |
| Previous applications | applications, refusals, refusal share, average term, amount asked vs. granted | 8 |
| Installment payments | share paid late, average and max days late, underpayment share, late share in the last year | 8 |

**Responsible lending:** gender and marital status are deliberately **excluded**. The US Equal Credit Opportunity Act (ECOA) prohibits using them in credit decisions.

**Modeling:**
- Stratified **80/20 train/test split**. The test set is never used for training or tuning.
- **Logistic regression baseline:** median imputation, scaling, one-hot encoding.
- **LightGBM:** native categorical handling, early stopping on a validation slice of the training data.
- **Metrics:** ROC-AUC, Gini, PR-AUC and KS, which are standard in credit risk.
- **Risk tiers** on predicted probability: Low < 5%, Medium 5–15%, High ≥ 15%. The portfolio default rate is about 8%.
- **Explanations:** LightGBM's built-in SHAP values show which factors pushed each applicant's score up or down.

## Results

<!-- Filled in after running on the Kaggle data: copy from results/model_comparison.csv and results/risk_tiers.csv -->

| Model | ROC-AUC | Gini | PR-AUC | KS |
|---|---:|---:|---:|---:|
| Logistic regression | _run to fill_ | | | |
| **LightGBM** | _run to fill_ | | | |

| Risk tier | Share of applicants | Actual default rate | Share of all defaults |
|---|---:|---:|---:|
| Low | | | |
| Medium | | | |
| High | | | |

<!--
![ROC curve](docs/images/roc_curve.png)
![Default rate by tier](docs/images/risk_tiers.png)
![Top features](docs/images/feature_importance.png)
-->

## Interactive app

```bash
streamlit run app/streamlit_app.py
```

- **Score an applicant:** enter income, loan details, credit scores and history to get the default probability, risk tier and the top factors raising or lowering the risk.
- **Model performance:** model comparison, tier table and charts.

## Get the data

The Home Credit data is free on Kaggle but requires accepting the competition rules, so it isn't stored in this repo.

1. Sign in to Kaggle, open [the competition](https://www.kaggle.com/c/home-credit-default-risk/rules) and click **I Understand and Accept**.
2. Download from the **Data** tab, or use the Kaggle API:
   ```bash
   pip install kaggle   # put your kaggle.json API token in ~/.kaggle/
   kaggle competitions download -c home-credit-default-risk -p data/raw
   ```
3. Unzip these four files into `data/raw/`: `application_train.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`.

## How to run

```bash
pip install -r requirements.txt
pip install -e .

python -m credit_risk            # features + training (about 5-10 minutes on a laptop)
streamlit run app/streamlit_app.py

python -m credit_risk --demo     # optional: try the whole pipeline on synthetic data first
pytest -q                        # tests (use synthetic data, no download needed)
```

Training writes:

| Path | Contents |
|---|---|
| `results/metrics.json`, `model_comparison.csv` | Test-set metrics for both models |
| `results/risk_tiers.csv` | Applicants, defaults and default rate per tier |
| `results/feature_importance.csv` | Feature importance (share of gain) |
| `models/lgbm_model.txt`, `metadata.json` | Model and scoring metadata used by the app |
| `docs/images/*.png` | ROC curve, tier chart, feature importance |

## Project structure

```
├── src/credit_risk/
│   ├── features.sql     Feature engineering (DuckDB SQL)
│   ├── features.py      Builds the feature table
│   ├── train.py         Logistic regression vs. LightGBM, evaluation, charts
│   ├── scoring.py       Scores one applicant + SHAP explanations
│   ├── synthetic.py     Synthetic Home Credit-format data for tests and demo
│   └── config.py        Feature lists, risk tiers, readable labels
├── app/streamlit_app.py
├── tests/               End-to-end tests on synthetic data (GitHub Actions)
├── models/  results/  docs/images/
└── data/raw/            Kaggle files go here (not committed)
```

## Data and license

Data: Home Credit Group via Kaggle, used under the competition's terms and not redistributed here. Code is MIT licensed.
