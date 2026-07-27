# Beyond the Credit Score
## A Machine Learning Approach to Predicting Loan Default with Explainable AI

[![Python](https://img.shields.io/badge/Python-3.11-blue)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-green)]()
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-red)]()

---

## The Problem

Every year lending institutions lose billions 
approving loans to borrowers who default. 
Traditional credit scoring relies on rigid rules 
and linear assumptions that miss the complex 
behavioural patterns distinguishing reliable 
borrowers from high-risk ones.

This project addresses that gap by learning 
directly from 150,000 real borrower records -- 
identifying the probabilistic signatures of 
default before a single dollar is disbursed.

---

## Live Dashboard

[Click here to access the CreditIQ dashboard]
(https://mycreditiqproject.streamlit.app/)

---

## Results

| Model | AUC-ROC | Notes |
|---|---|---|
| Logistic Regression | 0.824 | Baseline |
| Random Forest | 0.842 | Strong |
| XGBoost | 0.824 | Primary for SHAP |
| Ensemble | 0.844 | Best -- deployed |

Optimal classification threshold: 0.39
(business cost optimised -- not standard 0.50)

Top 3 default risk drivers (SHAP):
1. RevolvingUtilizationOfUnsecuredLines
2. TotalTimesLate
3. NumberRealEstateLoansOrLines

---

## What Makes This Project Different

Most credit risk portfolio projects report 
AUC and precision-recall and stop there.

This project goes further:

**Business Cost Optimisation**
Rather than maximising F1 score we calculated 
the actual dollar cost of each type of error:
- Missing a defaulter: $15,000 per case
- Wrongly rejecting a good borrower: $500 per case

We then found the exact threshold minimising 
total dollar loss -- shifting from the standard 
0.50 to 0.39 based on real financial logic.

**SHAP Explainability**
Every individual credit decision comes with a 
SHAP waterfall chart showing exactly which 
features drove the risk score -- satisfying 
explainable AI regulatory requirements under 
GDPR and the Equal Credit Opportunity Act.

**Deployed Interactive Dashboard**
The Streamlit dashboard allows loan officers to 
enter any borrower's details and receive an 
instant risk score with plain-English explanation 
-- not just a Jupyter notebook with static results.

---

## Python Engineering Architecture

| Module | File | Highlights |
|---|---|---|
| Data Collection | 01_data_collection.ipynb | Kaggle API, schema validation |
| EDA | 02_eda.ipynb | Defaulter vs non-defaulter comparison |
| Feature Engineering | 03_feature_engineering.ipynb | SMOTE, StandardScaler, 3 new features |
| Modelling | 04_modelling.ipynb | 4 models, ensemble, reusable functions |
| Evaluation | 05_evaluation.ipynb | AUC, F1, business cost, SHAP |
| Dashboard | app.py | 5-page Streamlit, real-time scoring |

---

## Key Engineering Decisions

**Separation of Concerns**
Each notebook handles exactly one pipeline stage.
No cross-notebook dependencies. Every notebook
runs independently from top to bottom.

**SMOTE on Training Data Only**
Synthetic minority oversampling applied 
exclusively to training data. Test set 
contains only real borrowers -- making 
every evaluation result genuinely honest.

**Stratified Train-Test Split**
Preserves the 6.68% default rate in both 
training and test sets preventing silent 
evaluation bias from class imbalance.

**Business Cost Threshold Optimisation**
Classification threshold optimised for minimum 
total dollar loss rather than maximum F1 score -- 
the approach used by real credit risk teams 
at financial institutions.

**Human-Readable Code**
Every variable named for what it contains.
Every function does one thing and is named 
clearly after that thing. No clever one-liners.
A loan officer could follow the logic.

---

## Dataset

| Property | Value |
|---|---|
| Name | Give Me Some Credit |
| Source | kaggle.com/c/GiveMeSomeCredit |
| Records | 150,000 real borrower profiles |
| Target | Default within 2 years (6.68% rate) |
| Challenge | Missing values, class imbalance, outliers |

---

## Project Structure
CreditIQ/
notebooks/
01_data_collection_and_understanding.ipynb
02_exploratory_data_analysis.ipynb
03_feature_engineering.ipynb
04_modelling.ipynb
05_evaluation.ipynb
data/
processed/ -- feature engineered CSVs
outputs/
models/ -- trained model pkl files
scaler.pkl
feature_names.pkl
optimal_threshold.pkl
evaluation_results.csv
charts/ -- saved evaluation charts
app.py -- Streamlit dashboard
requirements.txt
README.md
.gitignore
---

## How To Run

```bash
git clone https://github.com/MarvyGithub/CreditIQ
cd CreditIQ
pip install -r requirements.txt
streamlit run app.py
```

To reproduce from raw data:
1. Accept competition rules at kaggle.com/c/GiveMeSomeCredit
2. Run notebooks 01 through 05 in order
3. Then run streamlit run app.py

---

## Honest Limitations

1. Dataset represents US borrowers from a 
   specific period -- may not generalise to 
   other geographies without retraining

2. Business costs are realistic estimates --
   real banks use actual historical loss data
   for precise cost calibration

3. SHAP identifies correlation not causation --
   high credit utilisation correlates with 
   default but may proxy underlying risk factors

4. Model requires retraining as economic 
   conditions and borrower behaviour evolve

5. Demographic fairness testing conducted but 
   real deployment requires compliance review

---

## Technical Stack

Python -- pandas -- NumPy -- scikit-learn -- 
XGBoost -- SHAP -- imbalanced-learn -- 
Streamlit -- matplotlib -- seaborn -- 
joblib -- Git -- GitHub -- Streamlit Cloud

---

## About

**Aremu Gideon Marvelous**
Data Scientist and Economist

Economics graduate with published research 
in macroeconomic modelling and machine learning.
This project combines economics domain knowledge 
with production-grade Python ML engineering.

GitHub: github.com/MarvyGithub
LinkedIn: linkedin.com/in/aremugideonmarvelous
Email: aremumarvelous@gmail.com

Also see: MacroSense -- US Economic Forecasting System

---

*CreditIQ is for research and educational 
purposes only. Not financial advice.*
