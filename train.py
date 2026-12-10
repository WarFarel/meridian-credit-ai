import json
import os
import joblib
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import TARGET_COL, make_preprocessing_pipeline

# 1. Load dataset and do an 80/20 split
df = pd.read_csv("data/creditsense_applications.csv")
drop_cols = [c for c in [TARGET_COL, "applicant_id"] if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Compare two basic, classic models: Logistic Regression vs. Random Forest
models = {
    "Logistic Regression": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42)),
    ]),
}

THRESHOLD = 0.45
comparison_rows = []

print("\n=== 1. MODEL ARCHITECTURE COMPARISON ===")
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= THRESHOLD).astype(int)

    comparison_rows.append({
        "Architecture": name,
        "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
        "PR-AUC": round(average_precision_score(y_test, probs), 4),
        "Default Recall": round(recall_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds), 4),
        "F1 Score": round(f1_score(y_test, preds), 4),
    })

comparison_df = pd.DataFrame(comparison_rows)
print(comparison_df.to_string(index=False))

# Select Random Forest as the final model
best_name = "Random Forest"
best_model = models[best_name]
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= THRESHOLD).astype(int)

# 3. Bias & Fairness Audit across Residency Status & UK Region
print("\n=== 2. BIAS & FAIRNESS AUDIT (TEST SET) ===")

audit_df = X_test.copy()
audit_df["actual_default"] = y_test.values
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
            "Count": len(sub),
            "Approval Rate": round(approval_rate, 3),
            "Wrongly Declined (FPR)": round(fpr, 3),
            "Defaults Caught (TPR)": round(tpr, 3),
        })

    result = pd.DataFrame(rows)
    max_app = result["Approval Rate"].max()
    result["Disparate Impact Ratio"] = (result["Approval Rate"] / max_app).round(3)
    return result


residency_fairness = run_fairness_audit(audit_df, "residency_status")
print("\n--- Fairness by Residency Status ---")
print(residency_fairness.to_string(index=False))

region_fairness = run_fairness_audit(audit_df, "region")
print("\n--- Fairness by UK Region ---")
print(region_fairness.to_string(index=False))

# 4. Save model, SHAP explainer, and metadata for app.py
os.makedirs("model_artifacts", exist_ok=True)
joblib.dump(best_model, "model_artifacts/credit_model.joblib")

explainer = shap.TreeExplainer(best_model.named_steps["clf"])
joblib.dump(explainer, "model_artifacts/shap_explainer.joblib")

X_sample_transformed = best_model.named_steps["prep"].transform(X_train.iloc[:5])


def get_encoded_feature_names(prep_step, fallback_count):
    try:
        return list(prep_step.get_feature_names_out())
    except Exception:
        pass
    try:
        # Unwrap inner ColumnTransformer if prep_step is a Pipeline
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
    "feature_names": feature_names,
    "architecture_comparison": comparison_rows,
    "fairness_residency": residency_fairness.to_dict(orient="records"),
    "fairness_region": region_fairness.to_dict(orient="records"),
}

with open("model_artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved {best_name} model ({len(feature_names)} named features), SHAP explainer, and dashboard metrics to model_artifacts/.")