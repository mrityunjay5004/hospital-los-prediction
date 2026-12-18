# Hospital Length of Stay (LOS) Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-3.7%2B-11557c)

An end-to-end tabular machine learning pipeline to predict hospital **Length of Stay (LOS)** at the time of admission using clinical, demographic, and operational features—built with strict **patient-grouped validation**, **data-leakage prevention**, **temporal robustness checks**, and **subgroup error analysis**.

---

## Key Highlights

- **Leakage-Free Feature Design:** Restricted predictors strictly to 22 admission-time variables (`13` numeric, `9` categorical), excluding post-admission fields (`discharge_date`, `discharge_disposition`, `procedure_count`, `total_charges_inr`).
- **Patient-Grouped Validation:** Used `GroupShuffleSplit` (`4,483` train / `1,083` test rows, **0 patient overlap**) and 5-fold `GroupKFold` cross-validation by `patient_id` so repeat admissions never leak across splits.
- **Model Selection & Performance:** Compared a mean baseline (`DummyRegressor`), regularized linear model (`Ridge`), and gradient-boosted trees (`HistGradientBoostingRegressor`). **Ridge (`alpha=0.1`)** achieved the best cross-validated and held-out performance:
  - **Held-out Test MAE:** `1.523` days vs. `1.798` baseline (**~15.3% error reduction**)
  - **Held-out Test RMSE:** `1.904` days vs. `2.229` baseline
- **Temporal & Subgroup Robustness:** Validated model ranking on later admissions (`>= 2025-07-01`, including unseen patients) and audited error across hospital sites, age groups, triage acuity, sex, admission type, and insurance type.

---

## Dataset & Data Quality Engineering

The raw dataset (`5,633` admissions, `30` columns across `2,188` unique patients) contained realistic clinical data-entry and formatting issues. All cleaning steps are logged programmatically in `out/cleaning_log.csv` and documented with assumptions and residual risks in [`decisions.csv`](decisions.csv).

| Issue | Action Taken | Rows Affected |
|---|---|---|
| Exact duplicate rows | Dropped duplicate copies | 20 |
| Repeated `admission_id` | Retained first record per admission ID | 13 |
| Inconsistent categorical labels | Standardized `hospital_site` casing; mapped `'Resp. disease'` → `'Respiratory'` | 38 + 29 |
| Impossible clinical values | Set `age_years > 110` (`151`) and `heart_rate <= 0` (`-7`) to missing | 17 + 16 |
| Unit / scale anomalies *(inferred)* | Divided `bmi > 100` by 10; converted `temperature_c > 50` (°F → °C); scaled `oxygen_saturation_pct <= 1` (×100) | 23 + 24 + 22 |
| Missing `los_days` | Imputed from `discharge_date - admission_date` where valid | 21 |
| Target vs. date conflicts | Dropped rows where `los_days` disagreed with date gap or discharge preceded admission | 34 |

After cleaning, **5,566 admissions** remained (`los_days` mean: `4.11` days, SD: `2.25`, median: `4.0`, IQR: `3.0–6.0`, range: `0–12` days).

---

## Modeling Pipeline & Validation

1. **Preprocessing (`ColumnTransformer` fit inside CV):**
   - **Numeric (`13` features):** Median imputation + missingness indicators (`SimpleImputer(strategy="median", add_indicator=True)`) + `StandardScaler`.
   - **Categorical (`9` features):** `OneHotEncoder(handle_unknown="ignore")`.
2. **Models Evaluated (`GridSearchCV` with `GroupKFold(n_splits=5)`, optimizing negative MAE):**
   - `DummyRegressor(strategy="mean")`
   - `Ridge` (`alpha ∈ {0.1, 1, 10, 100}`)
   - `HistGradientBoostingRegressor` (`learning_rate ∈ {0.03, 0.1}`, `max_leaf_nodes ∈ {7, 15}`)
3. **Post-Processing:** Predictions are clipped at `0` days (`np.clip(..., 0, None)`).

### Held-Out Test & Cross-Validation Results

| Model | 5-Fold Group CV MAE (± SD) | Held-Out Test MAE | Held-Out Test RMSE | Selected |
|---|---:|---:|---:|---|
| Mean Baseline | 1.811 (± 0.041) | 1.798 | 2.229 | — |
| **Ridge (`alpha=0.1`)** | **1.563 (± 0.050)** | **1.523** | **1.904** | **Yes** |
| HistGradientBoosting | 1.582 (± 0.043) | 1.542 | 1.919 | — |

### Temporal Robustness Check (`admission_date >= 2025-07-01`)

Models were retrained on admissions before `2025-07-01` and evaluated on later admissions to check for temporal drift:

| Evaluation Cohort | `n` | Baseline MAE / RMSE | Ridge MAE / RMSE | HGB MAE / RMSE |
|---|---:|---:|---:|---:|
| All later admissions | 1,352 | 1.820 / 2.287 | **1.582 / 1.962** | 1.586 / 1.968 |
| Later, new patients only | 222 | 1.635 / 2.073 | **1.535 / 1.912** | 1.536 / 1.916 |

---

## Error Analysis & Feature Importance

### Top Predictors (Permutation Importance — MAE Increase on Test Set)

| Rank | Feature | MAE Increase (days) |
|---:|---|---:|
| 1 | `age_years` | 0.1375 |
| 2 | `triage_acuity` | 0.1132 |
| 3 | `comorbidity_count` | 0.0962 |
| 4 | `admission_type` | 0.0447 |
| 5 | `crp_mg_l` | 0.0231 |
| 6 | `primary_condition` | 0.0227 |
| 7 | `prior_admissions_12m` | 0.0185 |
| 8 | `oxygen_saturation_pct` | 0.0144 |

### Error Behavior by Actual LOS

| Actual LOS Bucket | `n` | MAE (days) | Mean Bias (Pred − Actual) | Mean Predicted |
|---|---:|---:|---:|---:|
| 0–1 days | 130 | 2.47 | +2.47 | 3.04 |
| 2–3 days | 297 | 1.30 | +1.17 | 3.71 |
| 4–5 days | 356 | 0.83 | -0.33 | 4.16 |
| 6–7 days | 225 | 1.75 | -1.68 | 4.70 |
| 8+ days | 75 | 3.34 | -3.34 | 5.27 |

- **Why long stays are under-predicted:** Comparing the 50 largest test errors against the rest of the test set shows they had longer actual stays (`6.04` vs. `4.08` days), were predominantly under-predicted (`70%` vs. `49%`), and underwent more **post-admission procedures** (`4.80` vs. `3.68`), which are unknown at admission time.

---

## Repository Structure

```text
hospital-los-prediction/
├── analysis.py          # End-to-end cleaning, EDA, modeling, temporal check, and evaluation
├── decisions.csv        # Structured log of data quality & modeling decisions and residual risks
├── predictions.csv      # Held-out test set predictions (admission_id, actual vs. predicted LOS)
├── report.pdf           # Written summary of approach, findings, and limitations
├── requirements.txt     # Python dependencies
├── AI_use.md            # AI assistance disclosure
├── figs/                # Generated EDA and evaluation plots (created on run)
└── out/                 # Generated CSV metrics, logs, and subgroup tables (created on run)
```

> **Note:** The raw dataset (`Dataset.xlsx`) is supplied separately and is not included in this repository.

---

## Quickstart

Requires **Python 3.10+** (tested on Python 3.10 / 3.11+). Place `Dataset.xlsx` in the repository root and run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python analysis.py
```

The script uses a fixed random seed (`SEED = 42`), runs in ~15–25 seconds, and outputs plots to `figs/`, summary tables to `out/`, and test predictions to `predictions.csv`.

---

## Limitations & Next Steps

- **Clinical Scope:** Predictions are intended for operational capacity planning/benchmarking, not individual patient clinical decisions.
- **Unconfirmed Unit Assumptions:** Inferred unit fixes (BMI ×10, °F → °C, fractional SpO2) should be verified with the data owner in production.
- **External Validity:** Data comes from a single hospital network; external and prospective validation is required before deployment.
- **Future Modeling Ideas:** Explore count/skew-aware objectives (e.g., Poisson/Gamma/Quantile regression or log-transformed targets) and prediction intervals to better capture tail risk on extended stays.
