import json
import os
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocess import engineer_features

# 1. Load dataset and create engineered financial ratios
df = pd.read_csv("credit_data.csv")
df = engineer_features(df)

TARGET = "default_24m"
drop_cols = [c for c in [TARGET, "applicant_id"] if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[TARGET]

# Keep an 80/20 stratified split so default rate stays balanced in train & test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Build preprocessing steps (impute missing values, scale numbers, one-hot encode categories)
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            cat_cols,
        ),
    ]
)

# 3. Compare two different model architectures
models = {
    "Logistic Regression (Baseline)": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Gradient Boosted Trees (Primary)": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=5, random_state=42
    ),
}

THRESHOLD = 0.35
comparison_rows = []
trained_models = {}

print("\n=== 1. MODEL ARCHITECTURE COMPARISON ===")
for name, clf in models.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    trained_models[name] = pipe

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

# Select the Gradient Boosted Trees model as our final production model
best_name = "Gradient Boosted Trees (Primary)"
best_model = trained_models[best_name]
test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= THRESHOLD).astype(int)

# 4. Bias & Fairness Audit across sensitive groups (Residency Status & UK Region)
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
        # False Positive Rate = good applicants wrongly declined
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        # True Positive Rate = actual defaulters correctly caught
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

# 5. Save model, SHAP explainer, and metadata for the Gradio web app
os.makedirs("model_artifacts", exist_ok=True)
joblib.dump(best_model, "model_artifacts/credit_model.joblib")

explainer = shap.TreeExplainer(best_model.named_steps["clf"])
joblib.dump(explainer, "model_artifacts/shap_explainer.joblib")

feature_names = best_model.named_steps["prep"].get_feature_names_out().tolist()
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

print("\nSaved trained model, SHAP explainer, and fairness audit to model_artifacts/.")