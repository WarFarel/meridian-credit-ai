import json
import os
import time
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import TARGET_COL, make_preprocessing_pipeline

SEED = 42

df = pd.read_csv("data/creditsense_applications.csv")
drop_cols = [c for c in [TARGET_COL, "applicant_id"] if c in df.columns]

X = df.drop(columns=drop_cols)
y = df[TARGET_COL]

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

models = {
    "Naive Baseline (Majority Class)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ]),
    "Logistic Regression (Linear Baseline)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
    ]),
    "HistGradientBoosting (Tree Boosting)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05, max_iter=150, random_state=SEED)),
    ]),
    "Random Forest (Constrained Depth=8)": Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=SEED)),
    ]),
}

comparison_rows = []
print("\n5-Fold CV Benchmark (Mean +/- Std):")
for name, pipe in models.items():
    scores = cross_validate(
        pipe, X_dev, y_dev, cv=cv,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall"},
    )
    comparison_rows.append({
        "Architecture": name,
        "5-Fold CV ROC-AUC": f"{scores['test_roc_auc'].mean():.4f} +/- {scores['test_roc_auc'].std():.4f}",
        "5-Fold CV PR-AUC": f"{scores['test_pr_auc'].mean():.4f} +/- {scores['test_pr_auc'].std():.4f}",
        "5-Fold CV Recall (0.50)": f"{scores['test_recall'].mean():.4f} +/- {scores['test_recall'].std():.4f}",
    })

print(pd.DataFrame(comparison_rows).to_string(index=False))

best_name = "Random Forest (Constrained Depth=8)"
best_model = models[best_name]
best_model.fit(X_dev, y_dev)

# Tune decision threshold using out-of-fold probabilities to satisfy Recall >= 0.80
oof_probs = np.zeros(len(X_dev))
for tr_idx, va_idx in cv.split(X_dev, y_dev):
    fold_pipe = Pipeline([
        ("prep", make_preprocessing_pipeline(scale_numeric=False)),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=SEED)),
    ])
    fold_pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
    oof_probs[va_idx] = fold_pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]

THRESHOLD = 0.45
for candidate_t in np.arange(0.65, 0.20, -0.01):
    if recall_score(y_dev, (oof_probs >= candidate_t).astype(int)) >= 0.80:
        THRESHOLD = round(float(candidate_t), 2)
        break

# Measure single-applicant p95 latency
latencies_ms = []
for i in range(min(100, len(X_test))):
    row_df = X_test.iloc[[i]]
    t0 = time.perf_counter()
    _ = best_model.predict_proba(row_df)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
p95_latency_ms = round(float(np.percentile(latencies_ms, 95)), 2)

# Compare against an unconstrained Random Forest (max_depth=None, 0.50 cutoff)
unconstrained_model = Pipeline([
    ("prep", make_preprocessing_pipeline(scale_numeric=False)),
    ("clf", RandomForestClassifier(n_estimators=150, max_depth=None, class_weight="balanced", random_state=SEED)),
])
unconstrained_model.fit(X_dev, y_dev)

test_probs = best_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= THRESHOLD).astype(int)
unc_probs = unconstrained_model.predict_proba(X_test)[:, 1]
unc_preds = (unc_probs >= 0.50).astype(int)

constraint_report = [
    {
        "Configuration": f"Constrained Production RF (max_depth=8, cutoff={THRESHOLD:.2f})",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "Test Default Recall": round(float(recall_score(y_test, test_preds)), 4),
        "Test F1 Score": round(float(f1_score(y_test, test_preds)), 4),
        "p95 Single Latency (ms)": p95_latency_ms,
    },
    {
        "Configuration": "Unconstrained RF (max_depth=None, default 0.50 cutoff)",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, unc_probs)), 4),
        "Test Default Recall": round(float(recall_score(y_test, unc_preds)), 4),
        "Test F1 Score": round(float(f1_score(y_test, unc_preds)), 4),
        "p95 Single Latency (ms)": p95_latency_ms,
    },
]

# Confusion matrix and misclassified cases for review
tn, fp, fn, tp = confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()
confusion_summary = {
    "True Negatives (Approved, Repaid)": int(tn),
    "False Positives (Declined, Would Repay)": int(fp),
    "False Negatives (Approved, Defaulted)": int(fn),
    "True Positives (Declined, Would Default)": int(tp),
    "Test Default Recall": round(float(tp / (tp + fn)), 4),
    "Test False Positive Rate": round(float(fp / (fp + tn)), 4),
}

error_df = X_test.copy()
error_df["actual_default"] = y_test.values
error_df["pred_prob"] = np.round(test_probs, 4)
error_df["pred_decline"] = test_preds

fn_cases = error_df[(error_df["actual_default"] == 1) & (error_df["pred_decline"] == 0)]
fp_cases = error_df[(error_df["actual_default"] == 0) & (error_df["pred_decline"] == 1)]
demo_error_cases = {
    "false_negative_example": fn_cases.iloc[0].to_dict() if len(fn_cases) > 0 else {},
    "false_positive_example": fp_cases.iloc[0].to_dict() if len(fp_cases) > 0 else {},
}

audit_df = X_test.copy()
audit_df["actual_default"] = y_test.values
audit_df["predicted_decline"] = test_preds


def run_fairness_audit(df_eval, group_col):
    rows = []
    for group_val, sub in df_eval.groupby(group_col):
        if len(sub) < 15:
            continue
        g_tn, g_fp, g_fn, g_tp = confusion_matrix(
            sub["actual_default"], sub["predicted_decline"], labels=[0, 1]
        ).ravel()
        n_total = len(sub)
        n_pos = int(g_tp + g_fn)
        n_neg = int(g_tn + g_fp)
        n_dec = int(g_tp + g_fp)

        default_rate = n_pos / n_total
        decline_rate = n_dec / n_total
        approval_rate = 1.0 - decline_rate
        fpr = g_fp / n_neg if n_neg > 0 else 0.0
        fnr = g_fn / n_pos if n_pos > 0 else 0.0

        rows.append({
            "Group": group_val,
            "Size": n_total,
            "Default Rate": f"{default_rate:.1%} ({n_pos}/{n_total})",
            "Decline Rate": f"{decline_rate:.1%} ({n_dec}/{n_total})",
            "FPR (Wrongly Declined)": f"{fpr:.1%} ({g_fp}/{n_neg})",
            "FNR (Missed Defaults)": f"{fnr:.1%} ({g_fn}/{n_pos})",
            "_approval_num": approval_rate,
        })

    result = pd.DataFrame(rows)
    max_app = result["_approval_num"].max()
    result["Disparate Impact Ratio"] = (result["_approval_num"] / max_app).round(3)
    return result.drop(columns=["_approval_num"])


residency_fairness = run_fairness_audit(audit_df, "residency_status")
region_fairness = run_fairness_audit(audit_df, "region")

X_test_neutral = X_test.copy()
X_test_neutral["residency_status"] = X_dev["residency_status"].mode()[0]
X_test_neutral["region"] = X_dev["region"].mode()[0]
neutral_probs = best_model.predict_proba(X_test_neutral)[:, 1]
neutral_preds = (neutral_probs >= THRESHOLD).astype(int)

neutral_audit = audit_df.copy()
neutral_audit["predicted_decline"] = neutral_preds
neutral_res_di = run_fairness_audit(neutral_audit, "residency_status")["Disparate Impact Ratio"].min()
orig_res_di = residency_fairness["Disparate Impact Ratio"].min()

mitigation_summary = [
    {
        "Stage": "Before Mitigation (Raw Features)",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "Test Recall": round(float(recall_score(y_test, test_preds)), 4),
        "Min Residency Disparate Impact": round(float(orig_res_di), 3),
        "80% Rule Compliant": "Yes" if orig_res_di >= 0.80 else "No",
    },
    {
        "Stage": "After Mitigation (Sensitive Attributes Neutralized)",
        "Test ROC-AUC": round(float(roc_auc_score(y_test, neutral_probs)), 4),
        "Test Recall": round(float(recall_score(y_test, neutral_preds)), 4),
        "Min Residency Disparate Impact": round(float(neutral_res_di), 3),
        "80% Rule Compliant": "Yes" if neutral_res_di >= 0.80 else "No",
    },
]

threshold_sweep = {}
for t in [round(x * 0.05, 2) for x in range(2, 17)]:
    t_preds = (test_probs >= t).astype(int)
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, t_preds, labels=[0, 1]).ravel()
    tmp = audit_df.copy()
    tmp["predicted_decline"] = t_preds
    min_di = run_fairness_audit(tmp, "residency_status")["Disparate Impact Ratio"].min()
    threshold_sweep[f"{t:.2f}"] = {
        "approval_rate": round(float((t_preds == 0).mean()), 3),
        "default_recall": round(float(t_tp / (t_tp + t_fn)) if (t_tp + t_fn) > 0 else 0.0, 3),
        "false_positive_rate": round(float(t_fp / (t_fp + t_tn)) if (t_fp + t_tn) > 0 else 0.0, 3),
        "min_disparate_impact": round(float(min_di), 3),
    }

dev_probs = best_model.predict_proba(X_dev)[:, 1]
bins = np.linspace(0, 1, 11)
dev_hist = np.clip(np.histogram(dev_probs, bins=bins)[0] / len(dev_probs), 1e-4, None)
test_hist = np.clip(np.histogram(test_probs, bins=bins)[0] / len(test_probs), 1e-4, None)
psi_value = round(float(np.sum((test_hist - dev_hist) * np.log(test_hist / dev_hist))), 4)

os.makedirs("model_artifacts", exist_ok=True)
joblib.dump(best_model, "model_artifacts/credit_model.joblib")

explainer = shap.TreeExplainer(best_model.named_steps["clf"])
joblib.dump(explainer, "model_artifacts/shap_explainer.joblib")

X_dev_enc = best_model.named_steps["prep"].transform(X_dev)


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
    best_model.named_steps["prep"], X_dev_enc.shape[1]
)

# Global SHAP importance and multi-seed stability check across background samples
sample_idx = np.random.RandomState(SEED).choice(len(X_dev_enc), size=min(200, len(X_dev_enc)), replace=False)
raw_global_shap = explainer.shap_values(X_dev_enc[sample_idx])
if isinstance(raw_global_shap, list):
    global_shap_matrix = np.asarray(raw_global_shap[1])
else:
    arr = np.asarray(raw_global_shap)
    global_shap_matrix = arr[:, :, 1] if arr.ndim == 3 else arr

mean_abs_shap = np.abs(global_shap_matrix).mean(axis=0)
top_global_indices = np.argsort(mean_abs_shap)[::-1][:10]

# Re-evaluate top-feature rank stability across 3 distinct background subsamples
top_sets = []
for s in [11, 22, 33]:
    sub_idx = np.random.RandomState(s).choice(len(X_dev_enc), size=min(150, len(X_dev_enc)), replace=False)
    bg_explainer = shap.TreeExplainer(
        best_model.named_steps["clf"],
        data=X_dev_enc[sub_idx],
        feature_perturbation="interventional",
    )
    sub_shap = bg_explainer.shap_values(X_dev_enc[sample_idx[:50]])
    if isinstance(sub_shap, list):
        sub_mat = np.asarray(sub_shap[1])
    else:
        sub_arr = np.asarray(sub_shap)
        sub_mat = sub_arr[:, :, 1] if sub_arr.ndim == 3 else sub_arr
    top_sets.append(set(np.argsort(np.abs(sub_mat).mean(axis=0))[::-1][:10]))

global_shap_summary = []
for idx in top_global_indices:
    appearance_count = sum(1 for st in top_sets if idx in st)
    global_shap_summary.append({
        "Feature": feature_names[idx].split("__")[-1],
        "Mean |SHAP| (Prob. Scale)": round(float(mean_abs_shap[idx]), 4),
        "Top-10 Stability (3 Seeds)": f"{appearance_count}/3 subsamples",
    })

metadata = {
    "selected_model": best_name,
    "threshold": THRESHOLD,
    "p95_latency_ms": p95_latency_ms,
    "psi_score": psi_value,
    "feature_names": feature_names,
    "architecture_comparison": comparison_rows,
    "constraint_report": constraint_report,
    "confusion_matrix": confusion_summary,
    "demo_error_cases": demo_error_cases,
    "global_shap_importance": global_shap_summary,
    "fairness_residency": residency_fairness.to_dict(orient="records"),
    "fairness_region": region_fairness.to_dict(orient="records"),
    "bias_mitigation_comparison": mitigation_summary,
    "threshold_sweep": threshold_sweep,
}

with open("model_artifacts/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved {best_name} | Cutoff={THRESHOLD:.2f} | p95 Latency={p95_latency_ms}ms | PSI={psi_value}")