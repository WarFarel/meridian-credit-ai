# Meridian Credit - Explainable Default Risk Prototype (COM300)

Machine learning credit-risk prototype and dual-audience explanation system built for Meridian Credit under UK FCA and EU AI Act (Annex III) requirements.

## Project Structure
- `preprocess.py` - Missing-value imputation with missingness indicators, structural-zero handling, categorical encoding (ordinal + out-of-scale separation), and pre-decision financial ratio engineering inside a scikit-learn pipeline.
- `train.py` - Runs a 5-fold stratified cross-validation benchmark (Naive Majority Baseline, Logistic Regression, HistGradientBoosting, and Constrained Random Forest), tunes the operating cutoff to enforce an 80% default recall floor, measures p95 single-applicant latency, audits subgroup fairness and bias mitigation, computes global SHAP feature stability, and exports artifacts to `model_artifacts/`.
- `app.py` - Local Gradio web application featuring an interactive loan assessment portal (with separated underwriter SHAP breakdowns, perturbation stability checks, and plain-English applicant notices with counterfactual options) and a governance dashboard.
- `test_pipeline.py` - Automated verification suite testing metadata completeness, probability monotonicity, recall and latency constraints, SHAP local additivity, and input validation.
- `model_artifacts/` - Saved production pipeline (`credit_model.joblib`), SHAP explainer (`shap_explainer.joblib`), and evaluation telemetry (`metadata.json`).
## How to Run Locally
1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate

2. Run the python requirements to download all the applications.

   ``python -m pip install -r requirements.txt``

4. Run the preprocessing command to preprocess the data.

    ``python preprocess.py``

6. Run the command to train the AI algorithms

    ``python train.py``

8. Run the application command that will open the local application on a web adress IP.

    ``python app.py``

*(Note: Because `train.py` imports `make_preprocessing_pipeline` directly from `preprocess.py`, users do not need to run `python preprocess.py` separately before `python train.py`.)*
