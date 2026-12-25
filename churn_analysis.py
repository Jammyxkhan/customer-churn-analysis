"""Customer churn analysis on a fully synthetic telecom dataset.

The data is generated in code with a fixed seed. It is NOT real customer
data and the metrics below describe only this synthetic dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
N_CUSTOMERS = 5000

NUMERIC = ["senior_citizen", "tenure_months", "monthly_charges", "total_charges",
           "support_calls", "late_payments", "paperless_billing"]
CATEGORICAL = ["gender", "contract_type", "internet_service", "payment_method"]


def generate_customers(n: int = N_CUSTOMERS, seed: int = SEED) -> pd.DataFrame:
    """Generate synthetic telecom customers; churn depends on known drivers."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No internet"], n, p=[0.35, 0.45, 0.20])
    tenure = np.where(contract == "Month-to-month", rng.integers(1, 37, n),
              np.where(contract == "One year", rng.integers(6, 61, n), rng.integers(12, 73, n)))
    base_charge = np.where(internet == "Fiber optic", 85, np.where(internet == "DSL", 55, 25))
    monthly = np.clip(rng.normal(base_charge, 12), 18, 130).round(2)
    support_calls = rng.poisson(1.2, n)
    late = rng.poisson(0.7, n)
    senior = rng.binomial(1, 0.16, n)
    paperless = rng.binomial(1, 0.6, n)

    # Known synthetic churn mechanism (log-odds), so findings are explainable.
    logit = (-2.05
             + 1.25 * (contract == "Month-to-month")
             - 0.55 * (contract == "Two year")
             + 0.55 * (internet == "Fiber optic")
             - 0.035 * tenure
             + 0.012 * (monthly - 60)
             + 0.38 * support_calls
             + 0.45 * late
             + 0.25 * senior
             + 0.20 * paperless)
    prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(1, n + 1)],
        "gender": rng.choice(["Female", "Male"], n),
        "senior_citizen": senior,
        "tenure_months": tenure,
        "contract_type": contract,
        "internet_service": internet,
        "payment_method": rng.choice(
            ["Electronic check", "Credit card", "Bank transfer", "Mailed check"], n,
            p=[0.35, 0.25, 0.25, 0.15]),
        "monthly_charges": monthly,
        "total_charges": (monthly * tenure * rng.normal(1.0, 0.03, n)).round(2),
        "support_calls": support_calls,
        "late_payments": late,
        "paperless_billing": paperless,
        "churn": churn,
    })
    return df


def tenure_band(months: int) -> str:
    if months <= 12:
        return "0-12 months"
    if months <= 24:
        return "13-24 months"
    if months <= 48:
        return "25-48 months"
    return "49+ months"


def segment_churn(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = (df.groupby(column)["churn"]
             .agg(customers="size", churned="sum", churn_rate="mean")
             .reset_index())
    out["churn_rate"] = out["churn_rate"].round(4)
    return out.sort_values("churn_rate", ascending=False).reset_index(drop=True)


def _metrics(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_models(df: pd.DataFrame) -> tuple[dict, pd.Series]:
    X, y = df[NUMERIC + CATEGORICAL], df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=SEED, class_weight="balanced_subsample", n_jobs=-1),
    }
    results = {}
    importances = pd.Series(dtype=float)
    for name, model in models.items():
        pipe = Pipeline([("preprocess", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        results[name] = _metrics(y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1])
        if name == "random_forest":
            names = pipe.named_steps["preprocess"].get_feature_names_out()
            importances = pd.Series(
                pipe.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)
    results["train_size"] = int(len(X_train))
    results["test_size"] = int(len(X_test))
    return results, importances


def make_charts(df: pd.DataFrame, results: dict, importances: pd.Series) -> list[str]:
    charts = ROOT / "charts"
    charts.mkdir(exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 12})
    saved = []

    def bar(frame, x, title, fname, ylabel="Churn rate"):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(frame[x].astype(str), frame["churn_rate"] * 100, color="#2563eb")
        ax.set_title(title); ax.set_ylabel(f"{ylabel} (%)"); ax.set_xlabel(x.replace("_", " ").title())
        for i, v in enumerate(frame["churn_rate"] * 100):
            ax.text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
        ax.set_ylim(0, max(frame["churn_rate"] * 100) * 1.18)
        fig.tight_layout(); fig.savefig(charts / fname); plt.close(fig); saved.append(fname)

    bar(segment_churn(df, "contract_type"), "contract_type", "Churn rate by contract type (synthetic)", "churn_by_contract.png")
    df2 = df.assign(tenure_band=df["tenure_months"].map(tenure_band))
    order = ["0-12 months", "13-24 months", "25-48 months", "49+ months"]
    tb = segment_churn(df2, "tenure_band").set_index("tenure_band").reindex(order).reset_index()
    bar(tb, "tenure_band", "Churn rate by tenure band (synthetic)", "churn_by_tenure_band.png")
    bar(segment_churn(df, "internet_service"), "internet_service", "Churn rate by internet service (synthetic)", "churn_by_internet_service.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df.loc[df.churn == 0, "monthly_charges"], bins=25, alpha=0.65, label="Stayed")
    ax.hist(df.loc[df.churn == 1, "monthly_charges"], bins=25, alpha=0.65, label="Churned")
    ax.set_title("Monthly charges by churn outcome (synthetic)")
    ax.set_xlabel("Monthly charges"); ax.set_ylabel("Customers"); ax.legend()
    fig.tight_layout(); fig.savefig(charts / "monthly_charges_by_churn.png"); plt.close(fig)
    saved.append("monthly_charges_by_churn.png")

    labels = ["Logistic Regression", "Random Forest"]
    f1 = [results["logistic_regression"]["f1"], results["random_forest"]["f1"]]
    auc = [results["logistic_regression"]["roc_auc"], results["random_forest"]["roc_auc"]]
    x = np.arange(2); fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, f1, 0.36, label="F1"); ax.bar(x + 0.18, auc, 0.36, label="ROC-AUC")
    ax.set_xticks(x, labels); ax.set_ylim(0, 1); ax.set_title("Model comparison (synthetic test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(charts / "model_comparison.png"); plt.close(fig)
    saved.append("model_comparison.png")

    top = importances.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.index, top.values, color="#0f766e")
    ax.set_title("Random Forest feature importance (synthetic)"); ax.set_xlabel("Importance")
    fig.tight_layout(); fig.savefig(charts / "feature_importance.png"); plt.close(fig)
    saved.append("feature_importance.png")
    return saved


def main() -> dict:
    df = generate_customers()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data" / "customers.csv", index=False)
    results, importances = train_models(df)
    charts = make_charts(df, results, importances)
    summary = {
        "dataset": "Synthetic telecom customers generated in code (seed=42); not real customer data.",
        "customers": int(len(df)),
        "churned": int(df["churn"].sum()),
        "overall_churn_rate": round(float(df["churn"].mean()), 4),
        "churn_by_contract": segment_churn(df, "contract_type").to_dict("records"),
        "churn_by_internet_service": segment_churn(df, "internet_service").to_dict("records"),
        "churn_by_payment_method": segment_churn(df, "payment_method").to_dict("records"),
        "models": results,
        "top_feature_importances": {k: round(float(v), 4) for k, v in importances.head(10).items()},
        "charts": charts,
    }
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
