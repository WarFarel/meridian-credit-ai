import json
import gradio as gr
import joblib
import numpy as np
import pandas as pd

model = joblib.load("model_artifacts/credit_model.joblib")
explainer = joblib.load("model_artifacts/shap_explainer.joblib")

with open("model_artifacts/metadata.json") as f:
    meta = json.load(f)

THRESHOLD = meta["threshold"]
SELECTED_MODEL = meta["selected_model"]
PSI_SCORE = meta["psi_score"]
P95_LATENCY = meta["p95_latency_ms"]
THRESHOLD_SWEEP = meta["threshold_sweep"]
FEATURE_NAMES = meta["feature_names"]

arch_df = pd.DataFrame(meta["architecture_comparison"])
constraint_df = pd.DataFrame(meta["constraint_report"])
global_shap_df = pd.DataFrame(meta["global_shap_importance"])
residency_df = pd.DataFrame(meta["fairness_residency"])
region_df = pd.DataFrame(meta["fairness_region"])
mitigation_df = pd.DataFrame(meta["bias_mitigation_comparison"])

REASON_MAP = {
    "debt_to_income_ratio": "Your existing borrowing is high compared to your yearly income.",
    "existing_debt_gbp": "Your current unpaid debt is higher than our lending limit for this loan.",
    "affordability_ratio": "Monthly living costs and loan repayments would take up too much of your monthly income.",
    "net_monthly_disposable_gbp": "Your remaining monthly income after regular expenses does not leave enough safety margin.",
    "expense_to_income_ratio": "Your regular monthly outgoings are high compared to your income.",
    "loan_to_income_ratio": "The loan amount requested is too large relative to your yearly income.",
    "loan_amount_gbp": "The requested loan amount carries higher repayment risk for your profile.",
    "num_late_payments_24m": "Your credit record shows late payments within the past two years.",
    "credit_history": "Your past credit repayment record does not meet our current lending criteria.",
    "clean_checking_tier": "Your current account balance shows a limited short-term cash buffer.",
    "has_no_checking_account": "We could not verify an active UK current account for repayments.",
    "savings_balance_gbp": "Your savings balance provides a limited cushion for unexpected expenses.",
    "months_in_current_job": "You have been in your current job for less time than our stability benchmark.",
    "years_at_current_address": "You have lived at your current address for less time than our stability benchmark.",
    "previous_application_declined": "A recent declined credit application indicates elevated borrowing pressure.",
    "is_thin_credit_file": "There is limited prior borrowing history on your credit file.",
}


def find_counterfactual_suggestion(applicant_df):
    orig_loan = float(applicant_df["loan_amount_gbp"].iloc[0])
    orig_debt = float(applicant_df["existing_debt_gbp"].iloc[0])
    orig_term = int(applicant_df["loan_term_months"].iloc[0])

    for pct in [0.10, 0.20, 0.30, 0.40, 0.50]:
        new_loan = round(orig_loan * (1.0 - pct), -2)
        if new_loan >= 1000:
            cand = applicant_df.copy()
            cand["loan_amount_gbp"] = new_loan
            if float(model.predict_proba(cand)[0, 1]) < THRESHOLD:
                return f"Reducing your requested loan amount from £{orig_loan:,.0f} to £{new_loan:,.0f} would meet our approval criteria."

    for target_term in [48, 60]:
        if target_term > orig_term:
            cand = applicant_df.copy()
            cand["loan_term_months"] = target_term
            if float(model.predict_proba(cand)[0, 1]) < THRESHOLD:
                return f"Extending the repayment term from {orig_term} to {target_term} months would lower monthly repayments enough to qualify."

    if orig_debt > 0:
        for paydown in [1000, 2500, 5000]:
            new_debt = max(0.0, orig_debt - paydown)
            cand = applicant_df.copy()
            cand["existing_debt_gbp"] = new_debt
            if float(model.predict_proba(cand)[0, 1]) < THRESHOLD:
                return f"Paying down existing debt from £{orig_debt:,.0f} to £{new_debt:,.0f} before reapplying would meet our criteria."

    return "Applying for a smaller loan amount or reducing existing borrowing may improve eligibility."


def get_shap_1d(df_in):
    s_raw = explainer.shap_values(model.named_steps["prep"].transform(df_in))
    if isinstance(s_raw, list):
        return np.asarray(s_raw[1])[0]
    s_arr = np.asarray(s_raw)
    return s_arr[0, :, 1] if s_arr.ndim == 3 else s_arr[0]


def check_application(
    residency_status, num_dependents, region, employment_status,
    months_in_current_job, annual_income_gbp, monthly_expenses_gbp,
    housing_status, years_at_current_address, existing_debt_gbp,
    num_existing_credit_lines, num_late_payments_24m, credit_history,
    has_savings_account, savings_balance_gbp, checking_account_status,
    loan_amount_gbp, loan_term_months, loan_purpose, has_guarantor,
    previous_application_declined, application_channel,
):
    empty_plot_df = pd.DataFrame(columns=["SHAP Contribution", "Feature"])

    if annual_income_gbp is None or float(annual_income_gbp) <= 0:
        return "INPUT ERROR: Annual income must be greater than £0.", pd.DataFrame(), empty_plot_df, "Please enter a valid annual income above £0 and resubmit."
    if loan_amount_gbp is None or float(loan_amount_gbp) <= 0:
        return "INPUT ERROR: Requested loan amount must be greater than £0.", pd.DataFrame(), empty_plot_df, "Please enter a valid loan amount above £0 and resubmit."
    if loan_term_months is None or int(loan_term_months) < 6:
        return "INPUT ERROR: Loan term must be at least 6 months.", pd.DataFrame(), empty_plot_df, "Please select a loan term of 6 months or longer."
    if float(monthly_expenses_gbp) < 0 or float(existing_debt_gbp) < 0 or float(savings_balance_gbp) < 0:
        return "INPUT ERROR: Financial balances cannot be negative.", pd.DataFrame(), empty_plot_df, "Please check that expenses, debt, and savings are £0 or higher."

    data = pd.DataFrame([{
        "residency_status": residency_status,
        "num_dependents": int(num_dependents),
        "region": region,
        "employment_status": employment_status,
        "months_in_current_job": int(months_in_current_job),
        "annual_income_gbp": float(annual_income_gbp),
        "monthly_expenses_gbp": float(monthly_expenses_gbp),
        "housing_status": housing_status,
        "years_at_current_address": float(years_at_current_address),
        "existing_debt_gbp": float(existing_debt_gbp),
        "num_existing_credit_lines": int(num_existing_credit_lines),
        "num_late_payments_24m": int(num_late_payments_24m),
        "credit_history": credit_history,
        "has_savings_account": has_savings_account,
        "savings_balance_gbp": float(savings_balance_gbp),
        "checking_account_status": checking_account_status,
        "loan_amount_gbp": float(loan_amount_gbp),
        "loan_term_months": int(loan_term_months),
        "loan_purpose": loan_purpose,
        "has_guarantor": has_guarantor,
        "previous_application_declined": previous_application_declined,
        "application_channel": application_channel,
    }])

    risk_prob = float(model.predict_proba(data)[0, 1])
    is_declined = risk_prob >= THRESHOLD
    is_borderline = abs(risk_prob - THRESHOLD) <= 0.05

    shap_vals = get_shap_1d(data)
    ev = np.asarray(explainer.expected_value).ravel()
    base_val = float(ev[1] if len(ev) > 1 else ev[0])

    p1 = data.copy()
    p1["annual_income_gbp"] *= 1.01
    p2 = data.copy()
    p2["monthly_expenses_gbp"] *= 1.01
    p1_vals = get_shap_1d(p1)
    p2_vals = get_shap_1d(p2)

    feature_impacts = []
    for name, score, s1, s2 in zip(FEATURE_NAMES, shap_vals, p1_vals, p2_vals):
        same_sign = (np.sign(score) == np.sign(s1)) and (np.sign(score) == np.sign(s2))
        max_shift = max(abs(score - s1), abs(score - s2))
        stable = "Stable (3/3)" if (same_sign and max_shift < 0.03) else "Sensitive"
        feature_impacts.append((name, float(score), stable))

    feature_impacts.sort(key=lambda item: abs(item[1]), reverse=True)
    top_6 = feature_impacts[:6]

    shap_table = pd.DataFrame([
        {
            "Encoded Feature": name.split("__")[-1],
            "SHAP Contribution (Prob. Scale)": round(score, 4),
            "Direction": "Increases Risk" if score > 0 else "Lowers Risk",
            "Perturbation Stability": stab,
        }
        for name, score, stab in top_6
    ])

    plot_df = pd.DataFrame([
        {
            "SHAP Contribution": round(score, 4),
            "Feature": name.split("__")[-1].replace("_", " ").title(),
        }
        for name, score, _ in reversed(top_6)
    ])

    review_flag = " | ESCALATED FOR HUMAN REVIEW (Borderline)" if is_borderline else ""
    tech_status = (
        f"TECHNICAL OUTPUT: {'DECLINE' if is_declined else 'APPROVE'} | "
        f"Predicted Default Risk: {risk_prob:.1%} vs Cutoff: {THRESHOLD:.1%} | "
        f"SHAP Baseline: {base_val:.3f} (Output Scale: Class-1 Default Probability){review_flag}\n"
        "Method Limitation: SHAP describes how the model weighed these inputs, not real-world causes of default."
    )

    if not is_declined:
        applicant_notice = (
            "Your loan application has been APPROVED.\n\n"
            "Your income, regular outgoings, and credit record meet Meridian Credit's lending standards.\n"
            "If any details on your application are incorrect, please let us know before signing your agreement."
        )
    else:
        reasons = []
        for name, score, _ in feature_impacts:
            if score <= 0:
                continue
            clean_name = name.split("__")[-1]
            if clean_name in REASON_MAP and REASON_MAP[clean_name] not in reasons:
                reasons.append(REASON_MAP[clean_name])
            elif clean_name.startswith("employment_status_"):
                msg = "Your current employment arrangement indicates less predictable monthly income."
                if msg not in reasons:
                    reasons.append(msg)
            if len(reasons) == 3:
                break

        if not reasons:
            reasons.append("Your overall financial profile did not meet our affordability and repayment criteria.")

        counterfactual_tip = find_counterfactual_suggestion(data)
        bullet_points = "\n".join(f"- {r}" for r in reasons)
        applicant_notice = (
            "Your loan application has been DECLINED.\n\n"
            "Main reasons for this decision:\n"
            f"{bullet_points}\n\n"
            "What you can do next:\n"
            f"- {counterfactual_tip}\n"
            "- Ask for a person to review this decision within 30 days.\n"
            "- Contact us to correct any wrong or outdated data on your application or credit file."
        )

    return tech_status, shap_table, plot_df, applicant_notice


def explain_threshold(sim_thresh):
    metrics = THRESHOLD_SWEEP.get(f"{round(sim_thresh, 2):.2f}")
    if metrics:
        return (
            f"Test-Set Performance at {sim_thresh:.0%} Cutoff -> "
            f"Approval Rate: {metrics['approval_rate']:.1%} | "
            f"Default Recall: {metrics['default_recall']:.1%} | "
            f"Wrongly Declined (FPR): {metrics['false_positive_rate']:.1%} | "
            f"Min Disparate Impact: {metrics['min_disparate_impact']:.3f}"
        )
    return f"Simulated cutoff: {sim_thresh:.0%}"


theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate", neutral_hue="neutral").set(
    body_background_fill_dark="#000000",
    block_background_fill_dark="#121212",
    block_border_color_dark="#2a2a2a",
    input_background_fill_dark="#1c1c1c",
    body_text_color_dark="#f5f5f5",
)

with gr.Blocks(title="Meridian Credit Risk & Governance Portal") as demo:
    gr.Markdown("# Meridian Credit — Loan Risk, Explainability & Governance Portal")
    gr.Markdown(
        f"**Production Model:** `{SELECTED_MODEL}` | **Risk Cutoff:** `{THRESHOLD:.0%}` | "
        f"**p95 Latency:** `{P95_LATENCY} ms` | **Drift PSI:** `{PSI_SCORE:.4f}`"
    )

    with gr.Tabs():
        with gr.Tab("1. Loan Assessment Tool"):
            with gr.Tabs():
                with gr.Tab("Step A: Personal & Job"):
                    with gr.Row():
                        residency = gr.Dropdown(["UK Citizen", "Settled Status", "Visa Holder"], value="UK Citizen", label="Residency Status")
                        region = gr.Dropdown(["London", "South East", "Midlands", "North West", "Yorkshire", "Scotland", "South West", "North East", "Wales", "Northern Ireland"], value="Midlands", label="UK Region")
                        housing = gr.Dropdown(["Renting", "Mortgage", "Living with family", "Owner"], value="Mortgage", label="Housing Status")
                    with gr.Row():
                        addr_years = gr.Slider(0, 30, value=4.0, step=0.5, label="Years at Current Address")
                        dependents = gr.Slider(0, 8, value=1, step=1, label="Number of Dependents")
                    with gr.Row():
                        emp_status = gr.Dropdown(["Permanent", "Self-employed", "Fixed-term", "Zero-hours", "Unemployed", "Retired"], value="Permanent", label="Employment Type")
                        job_months = gr.Slider(0, 240, value=36, step=1, label="Months in Current Job")

                with gr.Tab("Step B: Income & Credit"):
                    with gr.Row():
                        income = gr.Slider(0, 150000, value=38000, step=500, label="Annual Income (£)")
                        expenses = gr.Slider(0, 8000, value=1200, step=50, label="Monthly Expenses (£)")
                        existing_debt = gr.Slider(0, 60000, value=3500, step=250, label="Existing Debt (£)")
                    with gr.Row():
                        cred_hist = gr.Dropdown(["All paid on time", "Existing credits paid", "No credits taken", "Past delays", "Critical account"], value="All paid on time", label="Credit History")
                        credit_lines = gr.Slider(0, 15, value=3, step=1, label="Existing Credit Lines")
                        late_payments = gr.Slider(0, 10, value=0, step=1, label="Late Payments (Last 24 Months)")
                    with gr.Row():
                        chk_stat = gr.Dropdown(["500 GBP or more", "0 to 500 GBP", "Overdrawn", "No account"], value="500 GBP or more", label="Checking Account Balance")
                        has_sav = gr.Radio(["Yes", "No"], value="Yes", label="Has Savings Account?")
                        sav_bal = gr.Slider(0, 50000, value=4500, step=250, label="Savings Balance (£)")

                with gr.Tab("Step C: Loan Request"):
                    with gr.Row():
                        loan_amt = gr.Slider(0, 40000, value=8000, step=500, label="Requested Loan Amount (£)")
                        loan_term = gr.Slider(6, 60, value=36, step=6, label="Loan Term (Months)")
                        purpose = gr.Dropdown(["Car", "Debt consolidation", "Home improvement", "Education", "Other", "Business", "Holiday", "Medical"], value="Home improvement", label="Loan Purpose")
                    with gr.Row():
                        guarantor = gr.Radio(["Yes", "No"], value="No", label="Has Guarantor?")
                        prev_dec = gr.Radio(["Yes", "No"], value="No", label="Previously Declined?")
                        channel = gr.Dropdown(["Online", "Broker", "Branch", "Phone"], value="Online", label="Application Channel")

            with gr.Row():
                submit_btn = gr.Button("Assess Application", variant="primary")
                reset_btn = gr.ClearButton(value="Clear / Reset")

            tech_box = gr.Textbox(label="Underwriter Technical Summary (Probability, Baseline & Limitations)", lines=2, interactive=False)

            with gr.Row():
                shap_out = gr.Dataframe(label="Technical Explanation: SHAP Contributions & Perturbation Stability")
                shap_plot = gr.BarPlot(
                    x="SHAP Contribution",
                    y="Feature",
                    title="Local SHAP Risk Impact (+ Increases Risk / - Lowers Risk)",
                    height=260,
                )

            notice_out = gr.Textbox(
                label="Applicant Notice (Plain English & Counterfactual Options — No Scores or Feature Names)",
                lines=10,
                interactive=False,
            )

            inputs = [
                residency, dependents, region, emp_status, job_months, income,
                expenses, housing, addr_years, existing_debt, credit_lines,
                late_payments, cred_hist, has_sav, sav_bal, chk_stat, loan_amt,
                loan_term, purpose, guarantor, prev_dec, channel,
            ]
            reset_btn.add(inputs + [tech_box, shap_out, shap_plot, notice_out])
            submit_btn.click(fn=check_application, inputs=inputs, outputs=[tech_box, shap_out, shap_plot, notice_out])

            fp = meta["demo_error_cases"]["false_positive_example"]
fp_row = [
    fp["residency_status"],
    fp["num_dependents"],
    fp["region"],
    fp["employment_status"],
    fp["months_in_current_job"],
    fp["annual_income_gbp"],
    fp["monthly_expenses_gbp"],
    fp["housing_status"],
    fp["years_at_current_address"],
    fp["existing_debt_gbp"],
    fp["num_existing_credit_lines"],
    fp["num_late_payments_24m"],
    fp["credit_history"],
    fp["has_savings_account"],
    fp["savings_balance_gbp"],
    fp["checking_account_status"],
    fp["loan_amount_gbp"],
    fp["loan_term_months"],
    fp["loan_purpose"],
    fp["has_guarantor"],
    fp["previous_application_declined"],
    fp["application_channel"],
]

gr.Examples(
    label="Demo Scenarios (1. Clean Approval | 2. High-Risk Decline | 3. Edge Case | 4. False Positive APP-004472)",
    inputs=inputs,
    examples=[
        ["UK Citizen", 1, "Midlands", "Permanent", 48, 42000, 1100, "Mortgage", 5.0, 2000, 3, 0, "All paid on time", "Yes", 6000, "500 GBP or more", 7500, 36, "Car", "No", "No", "Online"],
        ["Visa Holder", 2, "London", "Zero-hours", 4, 21000, 1450, "Renting", 0.5, 14000, 5, 3, "Past delays", "No", 0, "Overdrawn", 12000, 24, "Debt consolidation", "No", "Yes", "Broker"],
        ["UK Citizen", 0, "London", "Permanent", 34, 116480, 4570, "Mortgage", 8.5, 0, 3, 0, "Existing credits paid", "No", 0, "0 to 500 GBP", 19800, 48, "Business", "No", "No", "Online"],
        fp_row,
    ],
)

        with gr.Tab("2. Model, Constraints & Fairness Dashboard"):
            gr.Markdown("### A. 5-Fold Cross-Validation Model Benchmark (Same Folds)")
            gr.Dataframe(value=arch_df, interactive=False)

            gr.Markdown("### B. Design Constraint Proof & Cost vs. Unconstrained Model")
            gr.Dataframe(value=constraint_df, interactive=False)

            gr.Markdown("### C. Global Feature Importance & Multi-Seed SHAP Stability")
            gr.Dataframe(value=global_shap_df, interactive=False)

            gr.Markdown("### D. Fairness Audit by Group (Size, Default Rate, Decline Rate, FPR & FNR with Denominators)")
            gr.Dataframe(value=residency_df, label="By Residency Status", interactive=False)
            gr.Dataframe(value=region_df, label="By UK Region", interactive=False)

            gr.Markdown("### E. Bias Mitigation Before vs. After")
            gr.Dataframe(value=mitigation_df, interactive=False)

            gr.Markdown("### F. Live Risk Cutoff Explorer (Test-Set Impact)")
            sim_slider = gr.Slider(0.10, 0.80, value=THRESHOLD, step=0.05, label="Simulated Risk Cutoff Threshold")
            sim_output = gr.Textbox(value=explain_threshold(THRESHOLD), label="Test-Set Metrics at Cutoff", interactive=False)
            sim_slider.change(fn=explain_threshold, inputs=sim_slider, outputs=sim_output)

if __name__ == "__main__":
    demo.launch(theme=theme, js="() => { document.body.classList.add('dark'); }")