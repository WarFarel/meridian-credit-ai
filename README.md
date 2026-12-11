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



# 3. Model Selection Justification and Empirical Evidence
I have tested four distinctive models that have been benchmarked across the same stabilised folds that the developement has split before having them evaluated on the held-out test set. This gave me a clear understanding and comparison from the more simple baseline up to the tree-based classifiers.

1. Naive Baseline (DummyClassifier) - Majority class) This always predicts that the borrower will be able to repay, Because most applicants do repay it sets the starting floor with 0.00 default recall and means that our real models will actually learn the useful risk patterns.

2. Logistic Regression (Class_Weight = "balanced") This is a standard straight forward banking model. It is fast acting while being easily readable, it treats each of the features indepentendly and does not use combined risk patterns, an example would be high debt to income paired with recent late payement.

3. HistGradientBoosting (max_depth=6 , learning_rate =0.05) A gradient boosting model uses the combined feature patterns pretty well, but because it builds the trees sequentially to fix the previous error it will be harder to inspect as well as audit then much more simpler Random Forest.

4. Constrained Random Forest ( n_estimator=150, max_depth=8, class_weight="balanced") is the model I selected. It has achieved the steady validation scores on the 5-fold cross validation ROC-AUC (0.8420 +/- 0.0114) and PR-AUC (0.6748 +/- 0.0126) with the low visible varation across folds.
   It also stops overfitting as the tree depth has a ceiling of 8 which then prevent the model from memorising the different tiny demographics helping to generalise the applicants. It is fast as it acts direclty with the shap.TreeExplainer in under 50ms per applicant keeping total response time under 200ms.


Table 1: 5-Fold cross Validation Model Benchmark
Shows how the models compare on the development set before touching test data.

<img width="595" height="826" alt="{0CEBA1BD-A87C-49CC-9D27-12F8003ABB28}" src="https://github.com/user-attachments/assets/99e191fb-f6cb-416b-8c8a-48afcbc2b411" />

  


   Comparing our constrained models against the unconstrained RandomForest does show the exact trade-off while applying our design rule. Capping the tree depth to 8 and lowering the cutoff from 0.50 to 0.40 pushes the default recall well above the 0.80 required minimum. the trade-off is a False Positive which I handle safely by sending borderline scores to human review.
   


Table 2: Impact of Design Constraints

<img width="586" height="377" alt="{100165B8-60CF-4CA6-88D0-FB766239CA1B}" src="https://github.com/user-attachments/assets/8b69d7a5-7941-42be-bc26-ef26d40a8cab" />

# 4. Explainability: Why SHAP Over LIME & Dual Audiences



