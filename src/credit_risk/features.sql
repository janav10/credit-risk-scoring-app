-- features.sql
-- Feature engineering for Home Credit in DuckDB. Builds one row per applicant
-- (SK_ID_CURR) from the application, credit bureau, previous application and
-- installment payment tables. {raw} is replaced with the path to data/raw.
-- DuckDB streams the CSVs, so the 13M-row installments file fits on a laptop.

CREATE OR REPLACE TEMP TABLE app AS
SELECT
    SK_ID_CURR,
    TARGET,
    -- CODE_GENDER and NAME_FAMILY_STATUS are intentionally excluded (fair lending, see config.py)
    NAME_CONTRACT_TYPE, FLAG_OWN_CAR, FLAG_OWN_REALTY, NAME_INCOME_TYPE,
    NAME_EDUCATION_TYPE, NAME_HOUSING_TYPE, OCCUPATION_TYPE, ORGANIZATION_TYPE,
    CNT_CHILDREN, CNT_FAM_MEMBERS,
    AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE,
    REGION_POPULATION_RELATIVE, REGION_RATING_CLIENT, REGION_RATING_CLIENT_W_CITY,
    DAYS_REGISTRATION, DAYS_ID_PUBLISH, DAYS_LAST_PHONE_CHANGE, OWN_CAR_AGE,
    AMT_REQ_CREDIT_BUREAU_YEAR, FLAG_DOCUMENT_3,
    EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3,
    -DAYS_BIRTH / 365.25                                         AS AGE_YEARS,
    -- 365243 is Home Credit's placeholder for "not employed" (mostly pensioners)
    CASE WHEN DAYS_EMPLOYED = 365243 THEN NULL ELSE -DAYS_EMPLOYED / 365.25 END AS EMPLOYED_YEARS,
    CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END           AS DAYS_EMPLOYED_ANOM
FROM read_csv_auto('{raw}/application_train.csv', sample_size=-1);

CREATE OR REPLACE TEMP TABLE bureau_feats AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                                     AS BUREAU_LOAN_COUNT,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)    AS BUREAU_ACTIVE_COUNT,
    AVG(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1.0 ELSE 0 END)  AS BUREAU_ACTIVE_SHARE,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Bad debt' THEN 1 ELSE 0 END)  AS BUREAU_BAD_DEBT_COUNT,
    MAX(DAYS_CREDIT)                                             AS BUREAU_DAYS_CREDIT_MAX,
    AVG(DAYS_CREDIT)                                             AS BUREAU_DAYS_CREDIT_MEAN,
    SUM(AMT_CREDIT_SUM)                                          AS BUREAU_CREDIT_SUM_TOTAL,
    SUM(AMT_CREDIT_SUM_DEBT)                                     AS BUREAU_DEBT_TOTAL,
    SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0)    AS BUREAU_DEBT_TO_CREDIT,
    SUM(AMT_CREDIT_SUM_OVERDUE)                                  AS BUREAU_OVERDUE_TOTAL,
    MAX(AMT_CREDIT_MAX_OVERDUE)                                  AS BUREAU_MAX_OVERDUE,
    MAX(CREDIT_DAY_OVERDUE)                                      AS BUREAU_DAY_OVERDUE_MAX,
    SUM(CNT_CREDIT_PROLONG)                                      AS BUREAU_PROLONG_TOTAL
FROM read_csv_auto('{raw}/bureau.csv', sample_size=-1)
GROUP BY SK_ID_CURR;

CREATE OR REPLACE TEMP TABLE prev_feats AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                                                  AS PREV_APP_COUNT,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END)        AS PREV_APPROVED_COUNT,
    SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END)         AS PREV_REFUSED_COUNT,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1.0 ELSE 0 END)       AS PREV_REFUSED_SHARE,
    AVG(AMT_CREDIT)                                                           AS PREV_AMT_CREDIT_MEAN,
    AVG(AMT_APPLICATION / NULLIF(AMT_CREDIT, 0))                              AS PREV_APP_TO_CREDIT_MEAN,
    MAX(DAYS_DECISION)                                                        AS PREV_DAYS_DECISION_MAX,
    AVG(CNT_PAYMENT)                                                          AS PREV_CNT_PAYMENT_MEAN
FROM read_csv_auto('{raw}/previous_application.csv', sample_size=-1)
GROUP BY SK_ID_CURR;

-- A single installment can be paid in several transactions: roll those up first.
CREATE OR REPLACE TEMP TABLE inst_level AS
SELECT
    SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
    MAX(DAYS_INSTALMENT)                AS days_due,
    MAX(DAYS_ENTRY_PAYMENT)             AS days_paid,
    MAX(AMT_INSTALMENT)                 AS amt_due,
    SUM(AMT_PAYMENT)                    AS amt_paid
FROM read_csv_auto('{raw}/installments_payments.csv', sample_size=-1)
GROUP BY SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER;

CREATE OR REPLACE TEMP TABLE inst_feats AS
SELECT
    SK_ID_CURR,
    COUNT(*)                                                                    AS INST_COUNT,
    AVG(CASE WHEN days_paid > days_due THEN 1.0 ELSE 0 END)                     AS INST_LATE_SHARE,
    AVG(GREATEST(days_paid - days_due, 0))                                      AS INST_DAYS_LATE_MEAN,
    MAX(GREATEST(days_paid - days_due, 0))                                      AS INST_DAYS_LATE_MAX,
    AVG(CASE WHEN amt_paid < amt_due - 1 THEN 1.0 ELSE 0 END)                   AS INST_UNDERPAID_SHARE,
    AVG(LEAST(amt_paid / NULLIF(amt_due, 0), 2))                                AS INST_PAYMENT_RATIO_MEAN,
    AVG(CASE WHEN days_due >= -365 THEN (CASE WHEN days_paid > days_due THEN 1.0 ELSE 0 END) END)
                                                                                AS INST_RECENT_LATE_SHARE,
    SUM(CASE WHEN days_paid IS NULL THEN 1 ELSE 0 END)                          AS INST_MISSED_COUNT
FROM inst_level
GROUP BY SK_ID_CURR;

CREATE OR REPLACE TABLE features AS
SELECT
    a.*,
    -- ratios
    a.AMT_CREDIT  / NULLIF(a.AMT_INCOME_TOTAL, 0)                AS CREDIT_TO_INCOME,
    a.AMT_ANNUITY / NULLIF(a.AMT_INCOME_TOTAL, 0)                AS ANNUITY_TO_INCOME,
    a.AMT_ANNUITY / NULLIF(a.AMT_CREDIT, 0)                      AS PAYMENT_RATE,
    a.AMT_GOODS_PRICE / NULLIF(a.AMT_CREDIT, 0)                  AS GOODS_TO_CREDIT,
    a.AMT_INCOME_TOTAL / NULLIF(a.CNT_FAM_MEMBERS, 0)            AS INCOME_PER_PERSON,
    a.EMPLOYED_YEARS / NULLIF(a.AGE_YEARS, 0)                    AS EMPLOYED_TO_AGE,
    -- external credit scores combined (list aggregates skip NULLs)
    list_avg([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS EXT_SOURCE_MEAN,
    list_min([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS EXT_SOURCE_MIN,
    list_stddev_samp([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) AS EXT_SOURCE_STD,
    b.* EXCLUDE (SK_ID_CURR),
    b.BUREAU_DEBT_TOTAL / NULLIF(a.AMT_INCOME_TOTAL, 0)          AS BUREAU_DEBT_TO_INCOME,
    p.* EXCLUDE (SK_ID_CURR),
    i.* EXCLUDE (SK_ID_CURR)
FROM app a
LEFT JOIN bureau_feats b USING (SK_ID_CURR)
LEFT JOIN prev_feats   p USING (SK_ID_CURR)
LEFT JOIN inst_feats   i USING (SK_ID_CURR);
