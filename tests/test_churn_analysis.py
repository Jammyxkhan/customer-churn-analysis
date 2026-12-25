import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from churn_analysis import generate_customers, segment_churn, tenure_band, train_models


def test_generation_is_deterministic_and_complete():
    a, b = generate_customers(500, seed=42), generate_customers(500, seed=42)
    assert a.equals(b)
    assert len(a) == 500
    assert a.isna().sum().sum() == 0
    assert set(a["churn"].unique()) <= {0, 1}
    assert 0.05 < a["churn"].mean() < 0.60


def test_segment_churn_counts_add_up():
    df = generate_customers(1000, seed=7)
    seg = segment_churn(df, "contract_type")
    assert seg["customers"].sum() == len(df)
    assert seg["churned"].sum() == df["churn"].sum()
    assert seg["churn_rate"].between(0, 1).all()


def test_tenure_bands():
    assert tenure_band(1) == "0-12 months"
    assert tenure_band(24) == "13-24 months"
    assert tenure_band(48) == "25-48 months"
    assert tenure_band(72) == "49+ months"


def test_models_return_valid_metrics():
    results, importances = train_models(generate_customers(1200, seed=42))
    assert results["train_size"] + results["test_size"] == 1200
    for name in ("logistic_regression", "random_forest"):
        m = results[name]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0 <= m[key] <= 1
        cm = m["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == results["test_size"]
    assert len(importances) > 0
    assert abs(importances.sum() - 1.0) < 1e-6
