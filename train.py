import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import TARGET_COL, make_preprocessing_pipeline

# 1. Load dataset and split 80/20
df = pd.read_csv("data/creditsense_applications.csv")
drop_cols = [c for c in [TARGET_COL, "applicant_id"] if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Multi-Architecture Benchmark with Cross-Validation & Calibration
models = {
    "Logistic Regression (Linear Baseline)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "HistGradientBoosting (Tree Boosting)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=150, random_state=42)),
    ]),
    "Random Forest (Calibrated)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", CalibratedClassifierCV(
            estimator=RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42),
            method="isotonic",
            cv=3,
        )),
    ]),
}

THRESHOLD = 0.45
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
comparison_rows = []

print("\n=== 1. MULTI-ARCHITECTURE BENCHMARK (5-FOLD CV + HELD-OUT TEST) ===")
for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)

    comparison_rows.append({
        "Architecture": name,
        "5-Fold CV AUC": round(float(cv_auc), 4),
        "Test ROC-AUC": round(float(roc_auc_score(y_test, probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, probs)), 4),
        "Brier Score (Calibration)": round(float(brier_score_loss(y_test, probs)), 4),
        "Default Recall": round(float(recall_score(y_test, preds)), 4),
        "F1 Score": round(float(f1_score(y_test, preds)), 4),
    })

comparison_df = pd.DataFrame(comparison_rows)
print(comparison_df.to_string(index=False))

# Select Random Forest (Calibrated) as production model
best_name = "Random Forest (Calibrated)"
best_model = models[best_name]
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= THRESHOLD).astype(int)

# Train an uncalibrated RF on the same preprocessor solely for exact TreeExplainer SHAP values
shap_rf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42)
X_train_enc = best_model.named_steps["prep"].transform(X_train)
shap_rf.fit(X_train_enc, y_train)

# 3. Bias & Fairness Audit
print("\n=== 2. BIAS & FAIRNESS AUDIT (TEST SET) ===")
audit_df = X_test.copy()
audit_df["actual_default"] = y_test.values
audit_df["risk_prob"] = test_probs
audit_df["predicted_decline"] = test_preds


def run_fairness_audit(df_eval, group_col):
    rows = []
    for group_val, sub in df_eval.groupby(group_col):
        if len(sub) < 15:
            continue
        tn, fp, fn, tp = confusion_matrix(
            sub["actual_default"], sub["predicted_decline"], labels=[0, 1]
        ).ravel()

        approval_rate = (sub["predicted_decline"] == 0).mean()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        rows.append({
            "Group": group_val,
            "Count": int(len(sub)),
            "Approval Rate": round(float(approval_rate), 3),
            "Wrongly Declined (FPR)": round(float(fpr), 3),
            "Defaults Caught (TPR)": round(float(tpr), 3),
        })

    result = pd.DataFrame(rows)
    max_app = result["Approval Rate"].max()
    result["Disparate Impact Ratio"] = (result["Approval Rate"] / max_app).round(3)
    return result


residency_fairness = run_fairness_audit(audit_df, "residency_status")
region_fairness = run_fairness_audit(audit_df, "region")

# 4. Bias Mitigation Ablation: Neutralize Sensitive Attributes at Inference
# Test what happens when residency_status & region are held at neutral baseline values
X_test_neutral = X_test.copy()
X_test_neutral["residency_status"] = X_train["residency_status"].mode()[0]
X_test_neutral["region"] = X_train["region"].mode()[0]
neutral_probs = best_model.predict_proba(X_test_neutral)[:, 1]
neutral_preds = (neutral_probs >= THRESHOLD).astype(int)

neutral_audit = audit_df.copy()
neutral_audit["predicted_decline"] = neutral_preds
neutral_res_di = run_fairness_audit(neutral_audit, "residency_status")["Disparate Impact Ratio"].min()
orig_res_di = residency_fairness["Disparate Impact Ratio"].min()

mitigation_summary = [
    {
        "Strategy": "Standard Feature Pipeline",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "Min Residency Disparate Impact": round(float(orig_res_di), 3),
        "80% Rule Compliant": "Yes" if orig_res_di >= 0.80 else "No",
    },
    {
        "Strategy": "Attribute-Neutralized (Bias Mitigation)",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, neutral_probs)), 4),
        "Min Residency Disparate Impact": round(float(neutral_res_di), 3),
        "80% Rule Compliant": "Yes" if neutral_res_di >= 0.80 else "No",
    },
]

# 5. Precompute Real Metrics Across Thresholds (0.10 to 0.80) for Tab 2C Slider
threshold_sweep = {}
for t in [round(x * 0.05, 2) for x in range(2, 17)]:
    t_preds = (test_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, t_preds, labels=[0, 1]).ravel()
    tmp = audit_df.copy()
    tmp["predicted_decline"] = t_preds
    min_di = run_fairness_audit(tmp, "residency_status")["Disparate Impact Ratio"].min()
    threshold_sweep[f"{t:.2f}"] = {
        "approval_rate": round(float((t_preds == 0).mean()), 3),
        "default_recall": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 3),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 3),
        "min_disparate_impact": round(float(min_di), 3),
    }

# 6. Compute Real Population Stability Index (PSI) between Train and Test Scores
train_probs = best_model.predict_proba(X_train)[:, 1]
bins = np.linspace(0, 1, 11)
train_hist = np.clip(np.histogram(train_probs, bins=bins)[0] / len(train_probs), 1e-4, None)
test_hist = np.clip(np.histogram(test_probs, bins=bins)[0] / len(test_probs), 1e-4, None)
psi_value = round(float(np.sum((test_hist - train_hist) * np.log(test_hist / train_hist))), 4)

# 7. Save artifacts
os.makedirs("model_artifacts", exist_ok=True)
joblib.dump(best_model, "model_artifacts/credit_model.joblib")

explainer = shap.TreeExplainer(shap_rf)
joblib.dump(explainer, "model_artifacts/shap_explainer.joblib")

X_sample_transformed = best_model.named_steps["prep"].transform(X_train.iloc[:5])


def get_encoded_feature_names(prep_step, fallback_count):
    try:
        return list(prep_step.get_feature_names_out())
    except Exception:
        pass
    try:
        col_trans = prep_step.steps[-1][1] if hasattr(prep_step, "steps") else prep_step
        if hasattr(col_trans, "get_feature_names_out"):
            return list(col_trans.get_feature_names_out())
        names = []
        for trans_name, trans, cols in col_trans.transformers_:
            if trans_name == "remainder" and trans == "drop":
                continue
            if hasattr(trans, "get_feature_names_out"):
                names.extend(trans.get_feature_names_out(cols))
            else:
                names.extend(list(cols))
        if len(names) == fallback_count:
            return names
    except Exception:
        pass
    return [f"feature_{i}" for i in range(fallback_count)]


feature_names = get_encoded_feature_names(
    best_model.named_steps["prep"], X_sample_transformed.shape[1]
)

metadata = {
    "selected_model": best_name,
    "threshold": THRESHOLD,
    "psi_score": psi_value,
    "feature_names": feature_names,
    "architecture_comparison": comparison_rows,
    "fairness_residency": residency_fairness.to_dict(orient="records"),
    "fairness_region": region_fairness.to_dict(orient="records"),
    "bias_mitigation_comparison": mitigation_summary,
    "threshold_sweep": threshold_sweep,
}

with open("model_artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved {best_name} ({len(feature_names)} features, PSI={psi_value}) to model_artifacts/.")