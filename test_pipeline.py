import json
import joblib
import numpy as np
import pandas as pd
import app

model = joblib.load("model_artifacts/credit_model.joblib")
explainer = joblib.load("model_artifacts/shap_explainer.joblib")

with open("model_artifacts/metadata.json") as f:
    meta = json.load(f)


def make_sample(**overrides):
    base = {
        "residency_status": "UK Citizen",
        "num_dependents": 1,
        "region": "Midlands",
        "employment_status": "Permanent",
        "months_in_current_job": 36,
        "annual_income_gbp": 38000.0,
        "monthly_expenses_gbp": 1200.0,
        "housing_status": "Mortgage",
        "years_at_current_address": 4.0,
        "existing_debt_gbp": 3500.0,
        "num_existing_credit_lines": 3,
        "num_late_payments_24m": 0,
        "credit_history": "All paid on time",
        "has_savings_account": "Yes",
        "savings_balance_gbp": 4500.0,
        "checking_account_status": "500 GBP or more",
        "loan_amount_gbp": 8000.0,
        "loan_term_months": 36,
        "loan_purpose": "Home improvement",
        "has_guarantor": "No",
        "previous_application_declined": "No",
        "application_channel": "Online",
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_1_artifact_and_metadata_completeness():
    required_keys = [
        "selected_model",
        "threshold",
        "p95_latency_ms",
        "psi_score",
        "architecture_comparison",
        "constraint_report",
        "confusion_matrix",
        "demo_error_cases",
        "global_shap_importance",
        "fairness_residency",
        "fairness_region",
        "bias_mitigation_comparison",
    ]
    for key in required_keys:
        assert key in meta, f"Missing metadata key: {key}"


def test_2_probability_bounds_and_risk_monotonicity():
    low_risk = make_sample(annual_income_gbp=65000.0, existing_debt_gbp=500.0, num_late_payments_24m=0)
    high_risk = make_sample(
        annual_income_gbp=19000.0,
        existing_debt_gbp=18000.0,
        num_late_payments_24m=4,
        credit_history="Past delays",
        checking_account_status="Overdrawn",
    )

    p_low = float(model.predict_proba(low_risk)[0, 1])
    p_high = float(model.predict_proba(high_risk)[0, 1])

    assert 0.0 <= p_low <= 1.0
    assert 0.0 <= p_high <= 1.0
    assert p_high > p_low, f"High-risk probability ({p_high:.4f}) must exceed low-risk ({p_low:.4f})"


def test_3_operational_design_constraints():
    cm = meta["confusion_matrix"]
    assert cm["Test Default Recall"] >= 0.80, f"Recall floor violated: {cm['Test Default Recall']}"
    assert meta["p95_latency_ms"] < 200.0, f"p95 latency ceiling violated: {meta['p95_latency_ms']} ms"


def test_4_shap_local_additivity():
    sample = make_sample()
    X_enc = model.named_steps["prep"].transform(sample)
    pred_prob = float(model.predict_proba(sample)[0, 1])

    raw_shap = explainer.shap_values(X_enc)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1])[0]
        base_val = float(np.asarray(explainer.expected_value)[1])
    else:
        arr = np.asarray(raw_shap)
        shap_vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
        ev = np.asarray(explainer.expected_value).ravel()
        base_val = float(ev[1] if len(ev) > 1 else ev[0])

    reconstructed = base_val + float(np.sum(shap_vals))
    assert np.isclose(reconstructed, pred_prob, atol=1e-3), (
        f"SHAP sum ({reconstructed:.4f}) diverged from predicted probability ({pred_prob:.4f})"
    )


def test_5_ui_input_validation_and_plain_english_separation():
    # Invalid negative/zero income should fail gracefully without raising an exception
    tech_err, shap_err, _, notice_err = app.check_application(
        "UK Citizen", 1, "Midlands", "Permanent", 36, 0, 1200, "Mortgage",
        4.0, 3500, 3, 0, "All paid on time", "Yes", 4500, "500 GBP or more",
        8000, 36, "Home improvement", "No", "No", "Online"
    )
    assert "INPUT ERROR" in tech_err
    assert shap_err.empty

    # Valid high-risk decline must not leak raw feature names or probability scores to applicant
    tech_ok, _, _, notice_ok = app.check_application(
        "Visa Holder", 2, "London", "Zero-hours", 4, 21000, 1450, "Renting",
        0.5, 14000, 5, 3, "Past delays", "No", 0, "Overdrawn",
        12000, 24, "Debt consolidation", "No", "Yes", "Broker"
    )
    assert "DECLINE" in tech_ok
    assert "DECLINED" in notice_ok
    assert "debt_to_income_ratio" not in notice_ok
    assert "SHAP" not in notice_ok


if __name__ == "__main__":
    tests = [
        ("TEST 1 [Step 4/8]: Artifact & Metadata Schema Completeness", test_1_artifact_and_metadata_completeness),
        ("TEST 2 [Step 4]: Probability Bounds & Risk Monotonicity", test_2_probability_bounds_and_risk_monotonicity),
        ("TEST 3 [Step 3]: Recall >= 0.80 & p95 Latency < 200ms Constraints", test_3_operational_design_constraints),
        ("TEST 4 [Step 6]: SHAP Local Additivity Consistency", test_4_shap_local_additivity),
        ("TEST 5 [Step 6/8]: Input Validation & Plain-English Notice Separation", test_5_ui_input_validation_and_plain_english_separation),
    ]
    for label, fn in tests:
        fn()
        print(f"PASS - {label}")