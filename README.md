# Customer Churn Analysis

A data-analyst / Python portfolio project by **Jameel Ur Rahman Khan**:
exploratory data analysis (EDA) and churn prediction for telecom-style
customers using **pandas, Matplotlib and scikit-learn**.

> **Honest scope:** the dataset is **fully synthetic**, generated in code by
> `churn_analysis.py` (5,000 customers, fixed seed = 42). It does not come
> from any real company or real customers. Churn was simulated from known
> drivers (contract type, tenure, monthly charges, support calls, late
> payments), so every finding and metric below describes only this
> generated data and is exactly reproducible.

## Questions answered

- What is the overall churn rate, and which segments churn most?
- How do contract type, tenure, internet service and payment method relate
  to churn?
- Can a simple model predict churn, and does Random Forest beat Logistic
  Regression on this data?

## Key findings (synthetic dataset)

- **Overall churn: 30.64%** (1,532 of 5,000 synthetic customers).
- **Contract type is the strongest segment split:** month-to-month customers
  churn at **45.31%** (1,266/2,794), vs **15.96%** for one-year
  (195/1,222) and **7.22%** for two-year contracts (71/984).
- **New customers churn most:** tenure 0–12 months churns at **49.54%**,
  falling to 35.76% (13–24 months), 25.32% (25–48 months) and **5.35%**
  at 49+ months.
- **Fiber-optic customers churn more** in this simulation (**38.66%**) than
  DSL (25.66%) or no-internet (20.62%) customers — fiber also carries the
  highest monthly charges in the generated data.
- **Payment method barely matters:** churn ranges only from 29.44%
  (bank transfer) to 31.18% (electronic check).
- Churned customers have shorter tenure on average (19.2 vs 30.5 months),
  higher monthly charges (69.83 vs 61.06), more support calls (1.45 vs
  1.07) and more late payments (0.93 vs 0.65).

## Model results (synthetic test set)

Train/test split: 3,750 / 1,250 customers, stratified, seed = 42.
Preprocessing: standard scaling for numeric features, one-hot encoding for
categorical features. Both models use balanced class weights.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7080 | 0.5164 | 0.7389 | **0.6079** | **0.7949** |
| Random Forest | 0.7200 | 0.5632 | 0.3838 | 0.4565 | 0.7365 |

**Logistic Regression wins on F1 and ROC-AUC** here — expected, because the
synthetic churn mechanism is itself logistic, so the simpler linear model
matches the data-generating process. Random Forest is slightly more
accurate overall but misses most churners (recall 0.3838 vs 0.7389), which
matters more when the goal is to flag at-risk customers. Full confusion
matrices are in `results.json`.

Top Random Forest feature importances: monthly charges (0.182),
total charges (0.182), tenure (0.176), month-to-month contract (0.079),
support calls (0.074) and late payments (0.063).

## Charts

![Churn by contract](charts/churn_by_contract.png)

![Churn by tenure band](charts/churn_by_tenure_band.png)

![Churn by internet service](charts/churn_by_internet_service.png)

![Monthly charges by churn](charts/monthly_charges_by_churn.png)

![Model comparison](charts/model_comparison.png)

![Feature importance](charts/feature_importance.png)

## Project structure

```
customer-churn-analysis/
├── churn_analysis.py          # data generation + EDA + models + charts
├── data/customers.csv         # generated synthetic dataset (5,000 rows)
├── charts/                    # generated PNG charts
├── results.json               # segment rates, metrics, importances
├── tests/test_churn_analysis.py
├── requirements.txt
└── requirements-dev.txt
```

## How to run

```bash
git clone https://github.com/Jammyxkhan/customer-churn-analysis.git
cd customer-churn-analysis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python churn_analysis.py         # regenerates data, charts, results.json
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q                        # 4 tests
```

## Tech stack

Python · pandas · NumPy · Matplotlib · scikit-learn
(Logistic Regression, Random Forest) · pytest

## Limitations

- Synthetic data only — patterns reflect the simulation assumptions in
  `generate_customers()`, not real customer behaviour.
- No hyperparameter tuning or cross-validation; a single stratified split
  is used for a clean, reproducible comparison.
- `total_charges` is derived from tenure × monthly charges, so it is
  correlated with both by construction.
