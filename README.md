# Meridian Credit - Explainable Default Risk Prototype (COM300)

Machine learning credit-risk prototype and dual-audience explanation system built for Meridian Credit under UK FCA and EU AI Act (Annex III) requirements.

## 1. Project Structure
- `preprocess.py` - Missing-value imputation with missingness indicators, structural-zero handling, categorical encoding (ordinal + out-of-scale separation), and pre-decision financial ratio engineering inside a scikit-learn pipeline.
- `train.py` - Runs a 5-fold stratified cross-validation benchmark (Naive Majority Baseline, Logistic Regression, HistGradientBoosting, and Constrained Random Forest), tunes the operating cutoff to enforce an 80% default recall floor, measures p95 single-applicant latency, audits subgroup fairness and bias mitigation, computes global SHAP feature stability, and exports artifacts to `model_artifacts/`.
- `app.py` - Local Gradio web application featuring an interactive loan assessment portal (with separated underwriter SHAP breakdowns, perturbation stability checks, and plain-English applicant notices with counterfactual options) and a governance dashboard.
- `test_pipeline.py` - Automated verification suite testing metadata completeness, probability monotonicity, recall and latency constraints, SHAP local additivity, and input validation.
- `model_artifacts/` - Saved production pipeline (`credit_model.joblib`), SHAP explainer (`shap_explainer.joblib`), and evaluation telemetry (`metadata.json`).
##  2. How to Run Locally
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

I have chosen SHAP (shap.TreeExplainer) instead of the LIMe for both the individual underwriting explenations and the overall feature checks that are included. TreeExplainer gives the exact feature calculations from the RandomForest tree splits, this means that the baseline risk plus all features scores always will equal the exact model predictions. In comparison, LIME relies on the random local sampl;ing which can give the slightly different top reasons if it is run twice within the same app. This is unsafe in regulated consumer lending. Additionally the TreeExplainer runsi in millisenocs where as LIME requires hundreds of guesses per person and would threaten the 200ms latency limits. Globally, all top-10 SHAP features—led by net_monthly_disposable_gbp (0.0687), affordability_ratio (0.0654), and expense_to_income_ratio (0.0416) ranked consistently across 3/3 random background subsamples.


In order to meet both the internal audits standards and customer clarity rules. app.py does seperate the explanation for the two different audiences. Underwriters have the visible class-1 impacts relative to the training baseline of the expected_value, a horizontal SHAP bar chart and a stability check testing each top feature under +- 1% changes to annual_income_gbp and monthly_expenses_gbp, and a clear note that SHAP shows how the model weighted correlated inputs rather than having the real-world causes proven. Applicants never see the raw probabilities or cuttofs as well as internal variable names. Instead they get the plain-English decline reasons and a live counterfactuialk check showing the smallest change that would be needed to qualify for the loand and and instruction on requesting the humand review within the 30 days or fixing innacurate data.


# 5. Held-Out Test Evaluation and Error Analysis

When tested once on the %20 of the unseen test set ( N = 1200), the production model has recorded 612 True Negatrive (Approved Borrowers who Repaid) and 281 False Positives (Declined Borrowers who would have repaid) 59 False Negatives ( Approved Borrowers who defaulted) and 248 True Positives (Declined Borrowers who have been defaulted) giving a held out default recall of 0.8078 or %80.78 and a false positive rate of 0.3147 or %31.47 

Reviewing the individual mistakes that have been saved within the demo_error_cases does highlight two different realistic edge cases.

- False Negative Example - This UK Citizen had been in a permament employement, 26.3 years at their address, and requested a modest £2000 in loan over 48 months, despite 2 past late payements, their long job and address stability kept their score just below the 0.40 cuttoff pointing to unobservable post-loan income or life shock.

- False Positive Example - The Applicant had permament employement and zero late payements, but requested £12400 over short-term 12 months. Because monthly expenseses plus loan repayements exceeded monthly income, the model flagged severe short-term affordability stress even though the borrower repaid on schedule which whos why human review and bank-statements will have to play crucial role in verification for the edge cases.

# 6.Regulatory Governance, Fairness Audit & Deployment Monitoring

Meridian Credit is built to comply with the UK and EU rules within the automated credit decisions. Under Annex III section 5(b) and Article 86 of the EU AI Act, Credit scoring is treated as high-risk AI requrinig documented risk controls, humand oversight via borderline escalation and clear explanations of the key decisions drivers. Under the FCA Consumenrs Duty (PRIN 2A) and CONC 5.2A, pre-loan affordability ratios prevent foreseeable harm from unafforedable borrowing and decline notices explain decision in plain language, while UK GDPR Article 22 and the UK Equality act 2010 are met through 30-Day human appeal rights, data correction channels and a subgroup fairness check against the four fifths Disparate Impact benchmarks.

Across residency_status all groups pass the 0.80 four-fifths rule (UK Citizen: 1.000, Visa Holder: 0.966, Settled Status: 0.889). Across region seven of ten UK regions pass (0.845 to 1.000), while Scotland (0.756), Yorkshire (0.735), and North East (0.702) fall slightly below 0.80 due to correlated regional income and expense distributions rather than direct regional weighting. Neutralising sensitive attributes (Bias Mitigation Comparison) preserves identical ROC-AUC (0.8310) and Recall (0.8078) while lifting minimum residency Disparate Impact to 0.900.


Table 3A : Disaggregated Subgroup Fairness Audit - Residency Status


<img width="729" height="413" alt="{0B7D6E13-BEC1-40E9-AD67-0785B87CB43B}" src="https://github.com/user-attachments/assets/011bb61b-b4ca-4402-b566-85eb92b9a2e9" />


Table 3B : Disaggregated Subgroup Fairness Audit

<img width="675" height="1053" alt="{AE8F3E1D-C97F-4481-8F38-217A2A450B9E}" src="https://github.com/user-attachments/assets/87162bcc-663d-4252-b0c4-ecaed86f03d8" />


Table 3C : Attribute-Neutralised Bias Mitigation Comparison


<img width="585" height="405" alt="{E68DEBA8-C2D4-46D7-B12E-D72BCC09D2A6}" src="https://github.com/user-attachments/assets/59e7c6ce-06a9-41cd-a4fa-e7c0f5828e68" />



# Model Card, Deployement And Post Deployement Monitoring

The saved model is constrained RandomForestClassifier intented solely for pre-origantion decision support on UK secure personal loans and out of scope for fully automated rejections without human appeal.
while test_pipeline.py acts as an automated release gate blocking deployment if recall drops below 0.80 or latency exceeds 200 ms. In production monitoring tracks Population Stability Index (currently PSI = 0.0345  well below the 0.20 drift alert threshold)  weekly approval and human-escalation rates (55.9% baseline approval at 0.40), and quarterly subgroup fairness re-audits as 24-month repayment outcomes mature, with instant rollback to prior .joblib versions if drift alerts trigger.

# 7. Automated Verification And Testing Evidence

1. Automated Verification Suite (Python test_pipeline.py)

   
   <img width="708" height="136" alt="{074F8460-8DC8-406F-9921-2E716DF62297}" src="https://github.com/user-attachments/assets/7329a84e-c12a-4c40-b675-377ca20bdddd" />

2. Underwriter Technical SHAP Assesment and Stability

   <img width="1911" height="458" alt="{46C917C8-1BCD-40E0-AAA9-3B6B9618B70B}" src="https://github.com/user-attachments/assets/2a5a3a0c-e5ce-4518-ba0f-941632c3ed6a" />


3. Plain English Applicant Notice

   <img width="729" height="301" alt="{26C5B240-3B2C-4DF7-BE63-97AF53DB1F89}" src="https://github.com/user-attachments/assets/d4e8d0d4-95a3-439c-abed-3b1ebae045d0" />

4. Governance, Fairness and Drift Dashboard

   <img width="1877" height="293" alt="{EBEFF687-01DC-478B-BE24-CDD1B5255E53}" src="https://github.com/user-attachments/assets/31f594d6-be61-4f3b-ab28-002cf0931c7d" />

   <img width="1909" height="508" alt="{21A6AC78-6E6D-4EDF-81B1-B496B17EAA72}" src="https://github.com/user-attachments/assets/9bab9eb6-8408-4134-9198-f1341597f977" />

   <img width="1895" height="738" alt="{1F70F891-6520-40A5-9429-7E867B3B322E}" src="https://github.com/user-attachments/assets/391d3063-54a3-4043-b27d-64f00bab43c3" />

   <img width="1911" height="436" alt="{00D084E4-7F8D-4E4A-B318-DE89EB439664}" src="https://github.com/user-attachments/assets/c3ab2983-f760-4cb9-af82-53830286d389" />


# 8. Engineering Decision Log and External Libraries 

Table 4 : Engineering Decision Log

<img width="701" height="1027" alt="{C62E4C1F-7FFA-4D56-AAA0-8089111260E4}" src="https://github.com/user-attachments/assets/4dd1cdcc-35b9-46dd-bed2-86fca0b5eab5" />


External Libraries Declaration: Built using Python, scikit-learn, shap, pandas, numpy, joblib, and gradio. All modelling decisions, fairness audits, and verification tests were executed and validated locally against the project dataset.

Reference list

Breiman, L. (2001) “Random forests,” Machine Learning, 45(1), pp. 5–32.


Lundberg, S. and Lee, S.-I. (2017) “A unified approach to interpreting model predictions,” arXiv:1705.07874 [cs, stat] [Preprint]. Available at: https://arxiv.org/abs/1705.07874 (Accessed: December 11, 2026).


Lundberg, S.M. et al. (2020) “From local explanations to global understanding with explainable AI for trees,” Nature Machine Intelligence, 2(1), pp. 56–67. Available at: https://doi.org/10.1038/s42256-019-0138-9.
