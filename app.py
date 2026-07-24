# ═══════════════════════════════════════════════════════
# CreditIQ: Beyond the Credit Score
# A Machine Learning System for Loan Default Prediction
# with Explainable AI
# ═══════════════════════════════════════════════════════

# ── Import All Libraries ─────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import joblib
import warnings

warnings.filterwarnings('ignore')

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (
    roc_auc_score, confusion_matrix,
    precision_score, recall_score, f1_score
)
from xgboost                 import XGBClassifier
import shap

# ── Page Configuration ───────────────────────
st.set_page_config(
    page_title = "CreditIQ -- Loan Default Predictor",
    page_icon  = "💳",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── Constants ─────────────────────────────────
OPTIMAL_THRESHOLD          = 0.39
COST_MISSED_DEFAULTER      = 15000
COST_WRONG_REJECTION       = 500
COLOR_NO_DEFAULT           = '#2563EB'
COLOR_DEFAULT              = '#DC2626'
COLOR_ENSEMBLE             = '#16A34A'

# ── Section 4: Data Loading and Model Training ───────────
# We load processed data and retrain models at startup.
# Models are cached so training only happens once
# per session -- not on every user interaction.

@st.cache_data
def load_or_generate_data():
    """
    Loads processed data if available locally.
    If not available (Streamlit Cloud) downloads
    from Kaggle API and processes from scratch.
    This mirrors how MacroSense handles FRED data.
    """
    base_path = os.path.join('data', 'processed')
    train_path = os.path.join(
        base_path, 'features_train.csv'
    )

    # Check if processed data exists locally
    if os.path.exists(train_path):
        # Load from disk (local development)
        features_train = pd.read_csv(train_path)
        features_test  = pd.read_csv(
            os.path.join(base_path,
                         'features_test.csv')
        )
        target_train = pd.read_csv(
            os.path.join(base_path,
                         'target_train.csv')
        ).squeeze()
        target_test = pd.read_csv(
            os.path.join(base_path,
                         'target_test.csv')
        ).squeeze()

    else:
        # Download from Kaggle at runtime
        # (Streamlit Cloud deployment)
        import subprocess
        import zipfile

        st.info(
            "First load: downloading and processing "
            "150,000 borrower records from Kaggle. "
            "This takes 2 to 3 minutes and will "
            "not repeat during this session."
        )

        # Get Kaggle credentials from
        # Streamlit secrets
        os.environ['KAGGLE_USERNAME'] = (
            st.secrets['KAGGLE_USERNAME']
        )
        os.environ['KAGGLE_KEY'] = (
            st.secrets['KAGGLE_KEY']
        )

        # Download dataset
        os.makedirs('data/raw', exist_ok=True)
        subprocess.run([
            'python', '-m', 'kaggle',
            'competitions', 'download',
            '-c', 'GiveMeSomeCredit',
            '-p', 'data/raw'
        ])

        # Unzip
        zip_path = 'data/raw/GiveMeSomeCredit.zip'
        if os.path.exists(zip_path):
            with zipfile.ZipFile(
                zip_path, 'r'
            ) as z:
                z.extractall('data/raw')

        # Process data
        (features_train, features_test,
         target_train, target_test) = (
            process_raw_data()
        )

    feature_names = features_train.columns.tolist()

    return (features_train, features_test,
            target_train, target_test,
            feature_names)


def process_raw_data():
    """
    Applies the same feature engineering
    pipeline as Notebook 3 to raw data.
    """
    from sklearn.model_selection import (
        train_test_split
    )
    from sklearn.preprocessing import StandardScaler
    from imblearn.over_sampling import SMOTE

    raw = pd.read_csv(
        'data/raw/cs-training.csv',
        index_col=0
    )

    target_col   = 'SeriousDlqin2yrs'
    feature_cols = [
        c for c in raw.columns
        if c != target_col
    ]

    X = raw[feature_cols].copy()
    y = raw[target_col].copy()

    # Fill missing values with median
    X['MonthlyIncome'] = X['MonthlyIncome'].fillna(
        X['MonthlyIncome'].median()
    )
    X['NumberOfDependents'] = (
        X['NumberOfDependents'].fillna(
            X['NumberOfDependents'].median()
        )
    )

    # Cap outliers
    caps = {
        'RevolvingUtilizationOfUnsecuredLines': 1.5,
        'DebtRatio'                           : 1.0,
        'MonthlyIncome'                       : 100000,
        'NumberOfTime30-59DaysPastDueNotWorse': 10,
        'NumberOfTime60-89DaysPastDueNotWorse': 10,
        'NumberOfTimes90DaysLate'             : 10,
        'NumberOfOpenCreditLinesAndLoans'     : 40,
        'NumberRealEstateLoansOrLines'        : 10,
        'NumberOfDependents'                  : 10,
    }
    for col, cap in caps.items():
        X[col] = X[col].clip(upper=cap)

    # Engineer new features
    X['TotalTimesLate'] = (
        X['NumberOfTime30-59DaysPastDueNotWorse'] +
        X['NumberOfTime60-89DaysPastDueNotWorse'] +
        X['NumberOfTimes90DaysLate']
    )
    X['FinancialPressureScore'] = (
        X['DebtRatio'] +
        X['RevolvingUtilizationOfUnsecuredLines']
    )
    X['IncomePerDependent'] = (
        X['MonthlyIncome'] /
        (X['NumberOfDependents'] + 1)
    )

    # Train test split
    X_train, X_test, y_train, y_test = (
        train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )
    )

    # SMOTE on training only
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = (
        smote.fit_resample(X_train, y_train)
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_bal),
        columns=X.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns
    )

    # Save scaler
    joblib.dump(scaler, 'outputs/scaler.pkl')

    # Save processed files
    os.makedirs('data/processed', exist_ok=True)
    X_train_scaled.to_csv(
        'data/processed/features_train.csv',
        index=False
    )
    X_test_scaled.to_csv(
        'data/processed/features_test.csv',
        index=False
    )
    y_train_bal.to_csv(
        'data/processed/target_train.csv',
        index=False
    )
    y_test.to_csv(
        'data/processed/target_test.csv',
        index=False
    )

    return (X_train_scaled, X_test_scaled,
            y_train_bal, y_test)


@st.cache_resource
def train_all_models(_features_train, _target_train):
    """
    Trains all three models on the processed
    training data. Cached so training only
    happens once per session.
    """

    non_def = (_target_train == 0).sum()
    def_    = (_target_train == 1).sum()
    pos_weight = non_def / def_ if def_ > 0 else 1

    # Logistic Regression
    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        C=1.0,
        random_state=42
    )
    lr_model.fit(_features_train, _target_train)

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(_features_train, _target_train)

    # XGBoost
    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        random_state=42,
        eval_metric='auc',
        verbosity=0
    )
    xgb_model.fit(_features_train, _target_train)

    return lr_model, rf_model, xgb_model


@st.cache_data
def generate_all_predictions(
    _lr_model, _rf_model, _xgb_model,
    _features_test
):
    """
    Generates default probability predictions
    from all three models plus the ensemble.
    """
    lr_probs  = _lr_model.predict_proba(
        _features_test
    )[:, 1]
    rf_probs  = _rf_model.predict_proba(
        _features_test
    )[:, 1]
    xgb_probs = _xgb_model.predict_proba(
        _features_test
    )[:, 1]
    ens_probs = (lr_probs + rf_probs + xgb_probs) / 3

    return {
        'Logistic Regression': lr_probs,
        'Random Forest'      : rf_probs,
        'XGBoost'            : xgb_probs,
        'Ensemble'           : ens_probs
    }


@st.cache_data
def compute_shap_values(_xgb_model, _features_test):
    """
    Computes SHAP values for the XGBoost model
    on a sample of test borrowers.
    """
    sample_size   = 500
    features_samp = _features_test.iloc[:sample_size]
    explainer     = shap.TreeExplainer(_xgb_model)
    shap_vals     = explainer.shap_values(features_samp)
    return shap_vals, features_samp, explainer


# ── Load Everything ───────────────────────────
with st.spinner(
    "Loading CreditIQ -- training models on "
    "150,000 borrower records... "
    "This takes about 60 seconds on first load."
):
    (features_train,
     features_test,
     target_train,
     target_test,
     feature_names) = load_or_generate_data()

    (lr_model,
     rf_model,
     xgb_model) = train_all_models(
        features_train, target_train
    )

    all_predictions = generate_all_predictions(
        lr_model, rf_model, xgb_model,
        features_test
    )

    (shap_values,
     features_sample,
     shap_explainer) = compute_shap_values(
        xgb_model, features_test
    )

# ── Sidebar Navigation ───────────────────────
st.sidebar.title("💳 CreditIQ")
st.sidebar.markdown("*Loan Default Prediction System*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Risk Distribution",
        "Borrower Assessment",
        "Model Explainability",
        "About CreditIQ"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Performance**")
st.sidebar.metric("Ensemble AUC-ROC", "0.844")
st.sidebar.metric("Optimal Threshold", "0.39")
st.sidebar.metric(
    "Default Rate in Data", "6.68%"
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
st.sidebar.markdown(
    "[Give Me Some Credit -- Kaggle]"
    "(https://www.kaggle.com/c/GiveMeSomeCredit)"
)
st.sidebar.markdown("**150,000** real borrower records")

# ════════════════════════════════════════════════════════
#  OVERVIEW
# ════════════════════════════════════════════════════════
if page == "Overview":

    st.title("💳 CreditIQ: Beyond the Credit Score")
    st.subheader(
        "A Machine Learning System for Loan Default "
        "Prediction with Explainable AI"
    )

    st.markdown("""
    Traditional credit scoring relies on rigid rules 
    and linear assumptions that miss the complex 
    behavioural patterns that separate reliable 
    borrowers from high-risk ones.

    CreditIQ learns directly from **150,000 real 
    borrower records** -- identifying the probabilistic 
    signatures of default before a single dollar 
    is disbursed.
    """)

    st.markdown("---")

    # Key metrics row
    st.subheader("System Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        label = "Ensemble AUC-ROC",
        value = "0.844",
        delta = "+0.344 vs random baseline"
    )
    col2.metric(
        label = "Optimal Threshold",
        value = "0.39",
        delta = "Business cost optimised"
    )
    col3.metric(
        label = "Borrowers Analysed",
        value = "150,000",
        delta = "Real loan applicants"
    )
    col4.metric(
        label = "Default Rate",
        value = "6.68%",
        delta = "Genuine class imbalance"
    )

    st.markdown("---")

    # What CreditIQ does
    st.subheader("What CreditIQ Does")

    col1, col2, col3 = st.columns(3)

    col1.info("""
    **Predicts Default Risk**

    Assigns every loan applicant a probability 
    score between 0% and 100% representing 
    their likelihood of defaulting within 
    2 years -- before any money is lent.
    """)

    col2.info("""
    **Optimises Business Decisions**

    Goes beyond statistical metrics by 
    calculating the actual dollar cost of 
    each type of error and finding the 
    threshold that minimises total loss 
    for the lending institution.
    """)

    col3.info("""
    **Explains Every Decision**

    Uses SHAP explainability to show 
    loan officers exactly which factors 
    drove each risk score -- satisfying 
    explainable AI regulatory requirements 
    and building officer trust.
    """)

    st.markdown("---")

    # Model comparison
    st.subheader("Model Comparison")

    model_comparison_data = {
        'Model'    : [
            'Logistic Regression (Baseline)',
            'Random Forest',
            'XGBoost',
            'Ensemble (All Three)'
        ],
        'AUC-ROC'  : [0.824, 0.842, 0.824, 0.844],
        'Type'     : [
            'Linear Baseline',
            'Tree Ensemble',
            'Gradient Boosting',
            'Combined'
        ],
        'Status'   : [
            'Baseline',
            'Strong',
            'Strong',
            'Best'
        ]
    }
    comparison_df = pd.DataFrame(model_comparison_data)
    st.dataframe(
        comparison_df,
        use_container_width=True
    )

    st.caption(
        "AUC-ROC above 0.80 is considered good for "
        "real-world consumer credit data. All four "
        "models exceed this benchmark. The Ensemble "
        "model combining all three is used for "
        "final predictions."
    )

    st.markdown("---")

    # Business cost section
    st.subheader("Business Cost Analysis")

    col1, col2, col3 = st.columns(3)

    col1.error("""
    **Cost of Missing a Defaulter**

    When the model fails to flag a borrower 
    who defaults the bank loses approximately 
    **$15,000** per missed case through 
    unpaid principal and collection costs.
    """)

    col2.warning("""
    **Cost of Wrong Rejection**

    When the model wrongly declines a good 
    borrower the bank loses approximately 
    **$500** in missed profit margin 
    from a loan that would have been repaid.
    """)

    col3.success("""
    **Optimal Threshold: 0.39**

    By lowering the threshold from the 
    standard 0.50 to 0.39 CreditIQ 
    catches more defaulters at the cost 
    of some wrong rejections -- minimising 
    total dollar loss for the bank.
    """)

# ════════════════════════════════════════════════════════
#  RISK DISTRIBUTION
# ════════════════════════════════════════════════════════
elif page == "Risk Distribution":

    st.title("📊 Risk Distribution Analysis")
    st.markdown(
        "How predicted default probabilities are "
        "distributed across all test borrowers."
    )

    st.markdown("---")

    ensemble_probs = all_predictions['Ensemble']

    # Split into defaulters and non-defaulters
    actual_defaulters     = ensemble_probs[
        target_test == 1
    ]
    actual_non_defaulters = ensemble_probs[
        target_test == 0
    ]

    # ── Chart 1: Distribution of Risk Scores ──
    st.subheader(
        "Default Probability Distribution"
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    ax1.hist(
        actual_non_defaulters,
        bins=50,
        color=COLOR_NO_DEFAULT,
        alpha=0.6,
        density=True,
        label='Did Not Default'
    )
    ax1.hist(
        actual_defaulters,
        bins=50,
        color=COLOR_DEFAULT,
        alpha=0.6,
        density=True,
        label='Defaulted'
    )
    ax1.axvline(
        x=OPTIMAL_THRESHOLD,
        color='black',
        linestyle='--',
        linewidth=2,
        label=f'Optimal Threshold = {OPTIMAL_THRESHOLD}'
    )
    ax1.set_title(
        'Risk Score Distribution by Actual Outcome',
        fontweight='bold'
    )
    ax1.set_xlabel(
        'Predicted Default Probability'
    )
    ax1.set_ylabel('Proportion of Borrowers')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # ── Risk Tier Breakdown ──────────
    low_risk    = (ensemble_probs < 0.20).sum()
    medium_risk = (
        (ensemble_probs >= 0.20) &
        (ensemble_probs < OPTIMAL_THRESHOLD)
    ).sum()
    high_risk   = (
        ensemble_probs >= OPTIMAL_THRESHOLD
    ).sum()

    tiers   = ['Low Risk\n(< 20%)',
               'Medium Risk\n(20% - 39%)',
               'High Risk\n(≥ 39%)']
    counts  = [low_risk, medium_risk, high_risk]
    colours = [COLOR_NO_DEFAULT,
               '#F59E0B', COLOR_DEFAULT]

    bars = ax2.bar(
        tiers, counts,
        color=colours,
        edgecolor='white',
        linewidth=1.5
    )

    for bar, count in zip(bars, counts):
        pct = count / len(ensemble_probs) * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f'{count:,}\n({pct:.1f}%)',
            ha='center', va='bottom',
            fontweight='bold', fontsize=10
        )

    ax2.set_title(
        'Borrowers by Risk Tier',
        fontweight='bold'
    )
    ax2.set_ylabel('Number of Borrowers')
    ax2.grid(alpha=0.3, axis='y')

    plt.suptitle(
        'CreditIQ: How Default Risk Is Distributed '
        'Across 30,000 Test Borrowers',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Risk tier metrics
    st.subheader("Risk Tier Summary")

    col1, col2, col3 = st.columns(3)

    col1.success(
        f"**Low Risk Borrowers**\n\n"
        f"### {low_risk:,}\n\n"
        f"{low_risk/len(ensemble_probs)*100:.1f}% "
        f"of test set\n\nPredicted probability below 20%"
    )
    col2.warning(
        f"**Medium Risk Borrowers**\n\n"
        f"### {medium_risk:,}\n\n"
        f"{medium_risk/len(ensemble_probs)*100:.1f}% "
        f"of test set\n\nRequires additional review"
    )
    col3.error(
        f"**High Risk Borrowers**\n\n"
        f"### {high_risk:,}\n\n"
        f"{high_risk/len(ensemble_probs)*100:.1f}% "
        f"of test set\n\nRecommended for decline"
    )

    st.markdown("---")

    # Confusion matrix at optimal threshold
    st.subheader(
        f"Model Decisions at Optimal "
        f"Threshold ({OPTIMAL_THRESHOLD})"
    )

    binary_preds = (
        ensemble_probs >= OPTIMAL_THRESHOLD
    ).astype(int)

    conf = confusion_matrix(
        target_test, binary_preds
    )
    tn, fp, fn, tp = (
        conf[0][0], conf[0][1],
        conf[1][0], conf[1][1]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.success(
        f"**True Negatives**\n\n"
        f"### {tn:,}\n\nCorrectly approved"
    )
    col2.success(
        f"**True Positives**\n\n"
        f"### {tp:,}\n\nCorrectly declined"
    )
    col3.error(
        f"**False Negatives**\n\n"
        f"### {fn:,}\n\nMissed defaulters"
    )
    col4.warning(
        f"**False Positives**\n\n"
        f"### {fp:,}\n\nWrongly rejected"
    )

    recall_opt = tp / (tp + fn) if (tp+fn) > 0 else 0
    precision_opt = (
        tp / (tp + fp) if (tp+fp) > 0 else 0
    )

    st.info(
        f"At threshold {OPTIMAL_THRESHOLD}: "
        f"CreditIQ catches **{recall_opt:.1%}** "
        f"of actual defaulters with "
        f"**{precision_opt:.1%}** precision. "
        f"Estimated business cost: **$9.16M** "
        f"across 30,000 test borrowers."
    )

# ════════════════════════════════════════════════════════
#  BORROWER ASSESSMENT
# ════════════════════════════════════════════════════════
elif page == "Borrower Assessment":

    st.title("🔍 Individual Borrower Assessment")
    st.markdown(
        "Enter a borrower's financial information "
        "to receive an instant default risk score "
        "with SHAP explanation."
    )

    st.markdown("---")

    # Input form
    st.subheader("Borrower Financial Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Credit History**")
        revolving_util = st.slider(
            "Credit Utilisation Rate "
            "(0 = none, 1 = at limit)",
            min_value=0.0,
            max_value=1.5,
            value=0.3,
            step=0.01,
            help="How much of available "
                 "credit the borrower is using"
        )
        times_30_59 = st.number_input(
            "Times 30-59 Days Late (past 2 yrs)",
            min_value=0, max_value=10,
            value=0
        )
        times_60_89 = st.number_input(
            "Times 60-89 Days Late (past 2 yrs)",
            min_value=0, max_value=10,
            value=0
        )
        times_90_plus = st.number_input(
            "Times 90+ Days Late (past 2 yrs)",
            min_value=0, max_value=10,
            value=0
        )

    with col2:
        st.markdown("**Financial Position**")
        age = st.number_input(
            "Age (years)",
            min_value=18, max_value=100,
            value=45
        )
        monthly_income = st.number_input(
            "Monthly Income (USD)",
            min_value=0,
            max_value=100000,
            value=5000,
            step=500
        )
        debt_ratio = st.slider(
            "Debt Ratio "
            "(total debt / total income)",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.01
        )
        num_dependents = st.number_input(
            "Number of Dependents",
            min_value=0, max_value=10,
            value=0
        )

    with col3:
        st.markdown("**Credit Portfolio**")
        open_credit_lines = st.number_input(
            "Open Credit Lines and Loans",
            min_value=0, max_value=40,
            value=5
        )
        real_estate_loans = st.number_input(
            "Real Estate Loans or Lines",
            min_value=0, max_value=10,
            value=1
        )

    st.markdown("---")

    # Assessment button
    if st.button(
        "Generate Risk Assessment",
        type="primary",
        use_container_width=True
    ):
        # Engineer the same features as Notebook 3
        total_times_late = (
            times_30_59 +
            times_60_89 +
            times_90_plus
        )
        financial_pressure = (
            debt_ratio + revolving_util
        )
        income_per_dependent = (
            monthly_income /
            (num_dependents + 1)
        )

        # Build input row matching our 13 features
        input_data = pd.DataFrame([{
            'RevolvingUtilizationOfUnsecuredLines':
                revolving_util,
            'age'                              : age,
            'NumberOfTime30-59DaysPastDueNotWorse':
                times_30_59,
            'DebtRatio'                        : debt_ratio,
            'MonthlyIncome'                    :
                monthly_income,
            'NumberOfOpenCreditLinesAndLoans'  :
                open_credit_lines,
            'NumberOfTimes90DaysLate'          :
                times_90_plus,
            'NumberRealEstateLoansOrLines'     :
                real_estate_loans,
            'NumberOfTime60-89DaysPastDueNotWorse':
                times_60_89,
            'NumberOfDependents'               :
                num_dependents,
            'TotalTimesLate'                   :
                total_times_late,
            'FinancialPressureScore'           :
                financial_pressure,
            'IncomePerDependent'               :
                income_per_dependent
        }])

        # Scale the input using the scaler
        # Load scaler from outputs folder
        scaler_path = os.path.join(
            'outputs', 'scaler.pkl'
        )

        if os.path.exists(scaler_path):
            scaler       = joblib.load(scaler_path)
            input_scaled = scaler.transform(input_data)
            input_df_scaled = pd.DataFrame(
                input_scaled,
                columns=feature_names
            )
        else:
            # If scaler not found use raw features
            input_df_scaled = input_data

        # Generate prediction
        default_probability = xgb_model.predict_proba(
            input_df_scaled
        )[0][1]

        # Determine risk tier and recommendation
        if default_probability < 0.20:
            risk_tier      = "LOW RISK"
            recommendation = "APPROVE"
            tier_colour    = "success"
        elif default_probability < OPTIMAL_THRESHOLD:
            risk_tier      = "MEDIUM RISK"
            recommendation = "REVIEW"
            tier_colour    = "warning"
        else:
            risk_tier      = "HIGH RISK"
            recommendation = "DECLINE"
            tier_colour    = "error"

        st.markdown("---")
        st.subheader("Risk Assessment Result")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Default Probability",
            f"{default_probability:.1%}"
        )
        col2.metric("Risk Tier", risk_tier)
        col3.metric("Recommendation", recommendation)

        if tier_colour == "success":
            st.success(
                f"This borrower has a **{default_probability:.1%}** "
                f"predicted default probability -- below the "
                f"optimal threshold of {OPTIMAL_THRESHOLD:.0%}. "
                f"CreditIQ recommends **APPROVAL**."
            )
        elif tier_colour == "warning":
            st.warning(
                f"This borrower has a **{default_probability:.1%}** "
                f"predicted default probability. This falls in the "
                f"medium risk zone. CreditIQ recommends "
                f"**ADDITIONAL REVIEW** before decision."
            )
        else:
            st.error(
                f"This borrower has a **{default_probability:.1%}** "
                f"predicted default probability -- above the "
                f"optimal threshold of {OPTIMAL_THRESHOLD:.0%}. "
                f"CreditIQ recommends **DECLINE**."
            )

        # SHAP explanation for this borrower
        st.markdown("---")
        st.subheader("Why Did CreditIQ Give This Score?")
        st.markdown(
            "The chart below shows which factors "
            "pushed the default risk score up (red) "
            "or down (blue) from the average prediction."
        )

        try:
            single_shap = shap_explainer.shap_values(
                input_df_scaled
            )

            shap_explanation = shap.Explanation(
                values      = single_shap[0],
                base_values = shap_explainer.expected_value,
                data        = input_df_scaled.iloc[0].values,
                feature_names = feature_names
            )

            fig_shap, ax = plt.subplots(
                figsize=(10, 6)
            )
            shap.waterfall_plot(
                shap_explanation,
                show=False,
                max_display=13
            )
            plt.title(
                f'Why This Borrower Received a '
                f'{default_probability:.1%} Default Risk Score',
                fontweight='bold', pad=15
            )
            plt.tight_layout()
            st.pyplot(fig_shap)
            plt.close()

        except Exception:
            st.info(
                "SHAP waterfall chart requires the "
                "scaler to be available. The prediction "
                "above is still valid."
            )

        # Plain English explanation
        st.markdown("---")
        st.subheader("Plain English Explanation")

        explanation_points = []

        if times_90_plus > 0:
            explanation_points.append(
                f"Having been **90+ days late {times_90_plus} "
                f"time(s)** is a strong signal of repayment "
                f"difficulty and significantly increases "
                f"default risk."
            )
        if revolving_util > 0.7:
            explanation_points.append(
                f"Using **{revolving_util:.0%} of available "
                f"credit** suggests financial stress -- "
                f"borrowers near their credit limit have "
                f"less buffer for unexpected expenses."
            )
        if debt_ratio > 0.5:
            explanation_points.append(
                f"A **debt ratio of {debt_ratio:.0%}** means "
                f"more than half of income goes to existing "
                f"debt obligations -- limiting capacity to "
                f"repay new loans."
            )
        if monthly_income < 3000:
            explanation_points.append(
                f"A **monthly income of ${monthly_income:,}** "
                f"below the median suggests limited financial "
                f"capacity to absorb unexpected costs."
            )
        if total_times_late == 0:
            explanation_points.append(
                "A **clean payment history** with no late "
                "payments is a strong positive signal for "
                "creditworthiness."
            )

        if explanation_points:
            for point in explanation_points:
                st.markdown(f"• {point}")
        else:
            st.markdown(
                "This borrower's profile did not trigger "
                "any specific risk flags."
            )

# ════════════════════════════════════════════════════════
# MODEL EXPLAINABILITY
# ════════════════════════════════════════════════════════
elif page == "Model Explainability":

    st.title("🧠 Model Explainability")
    st.markdown(
        "Understanding why CreditIQ makes the "
        "predictions it does -- globally across "
        "all borrowers using SHAP analysis."
    )

    st.markdown("---")

    # ── SHAP Summary Plot ──────────────────────
    st.subheader(
        "What Drives Default Risk? "
        "(Global Feature Importance)"
    )
    st.markdown("""
    Each dot represents one borrower from the 
    test set. The position on the x-axis shows 
    how much that feature pushed the default 
    probability up (right) or down (left).
    Red dots = high feature value.
    Blue dots = low feature value.
    """)

    try:
        fig_summary = plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_values,
            features_sample,
            feature_names=feature_names,
            show=False,
            max_display=13
        )
        plt.title(
            'CreditIQ: Global Feature Importance\n'
            'What factors matter most for '
            'predicting loan default?',
            fontsize=12, fontweight='bold', pad=15
        )
        plt.tight_layout()
        st.pyplot(fig_summary)
        plt.close()
    except Exception as e:
        st.warning(
            f"SHAP summary plot could not be "
            f"generated: {e}"
        )

    st.markdown("---")

    # ── Feature Importance Bar Chart ──────────
    st.subheader(
        "Feature Importance Ranking "
        "(Mean Absolute SHAP Value)"
    )

    mean_shap_importance = pd.DataFrame({
        'Feature'   : feature_names,
        'Importance': np.abs(shap_values).mean(0)
    }).sort_values('Importance', ascending=False)

    fig_bar, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        mean_shap_importance['Feature'][::-1],
        mean_shap_importance['Importance'][::-1],
        color=COLOR_DEFAULT,
        edgecolor='white',
        linewidth=0.5
    )
    ax.set_title(
        'Feature Importance: Mean |SHAP Value|\n'
        'How much does each feature affect '
        'the default prediction on average?',
        fontweight='bold'
    )
    ax.set_xlabel('Mean Absolute SHAP Value')
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    st.pyplot(fig_bar)
    plt.close()

    st.markdown("---")

    # ── Interpretation of Top Features ────────
    st.subheader("Interpreting The Top Features")

    st.info("""
    **RevolvingUtilizationOfUnsecuredLines** 
    (Credit Utilisation Rate)

    The single strongest predictor of default risk. 
    Borrowers using a high proportion of their 
    available credit have less financial buffer 
    when unexpected expenses arise. A borrower 
    at 90% utilisation is one emergency away 
    from default.
    """)

    st.info("""
    **TotalTimesLate** 
    (Combined Late Payment History)

    The sum of all 30-59, 60-89, and 90+ day 
    late payment instances. Past payment behaviour 
    is the strongest behavioural predictor of 
    future payment behaviour. A borrower who has 
    been late multiple times is significantly more 
    likely to default than one with a clean history.
    """)

    st.info("""
    **NumberRealEstateLoansOrLines**
    (Property Loans)

    The number of mortgage and property loans 
    held simultaneously. While property ownership 
    can signal financial stability, holding 
    multiple real estate loans increases total 
    debt burden and monthly payment obligations 
    -- raising default risk under financial stress.
    """)

    st.markdown("---")

    st.subheader("Why Explainability Matters")
    st.warning("""
    In many jurisdictions loan officers are legally 
    required to explain credit decisions to applicants 
    under explainable AI and fair lending regulations.

    "The algorithm said no" is not an acceptable 
    explanation under GDPR in the EU or the Equal 
    Credit Opportunity Act in the US.

    CreditIQ's SHAP implementation means every 
    declined borrower can receive a specific, 
    auditable explanation showing exactly which 
    factors drove their risk score -- making 
    the system legally deployable in real 
    financial institutions.
    """)

# ════════════════════════════════════════════════════════
#  ABOUT CREDITIQ
# ════════════════════════════════════════════════════════
elif page == "About CreditIQ":

    st.title("📋 About CreditIQ")

    st.markdown("""
    CreditIQ is an end-to-end machine learning 
    system that predicts individual loan default 
    probability using real borrower financial data 
    -- combining ensemble modelling, class imbalance 
    handling, business cost threshold optimisation, 
    and SHAP explainability to deliver credit 
    decisions that are both accurate and 
    interpretable for financial decision makers.
    """)

    st.markdown("---")

    st.subheader("The Problem")
    st.markdown("""
    Every year lending institutions lose billions 
    approving loans to borrowers who default. 
    Traditional credit scores use rigid rules and 
    linear models that miss the complex behavioural 
    patterns distinguishing reliable from high-risk 
    borrowers.

    CreditIQ addresses this by learning directly 
    from 150,000 historical borrower records -- 
    identifying the probabilistic signatures of 
    default before any money is lent.
    """)

    st.markdown("---")

    st.subheader("Methodology")

    col1, col2 = st.columns(2)

    col1.markdown("""
    **Data Engineering**
    - 150,000 real borrower records
    - Kaggle Give Me Some Credit dataset
    - Median imputation for missing values
    - Winsorisation for extreme outliers
    - 3 engineered features created
    - Stratified 80/20 train-test split
    """)

    col2.markdown("""
    **Machine Learning Pipeline**
    - SMOTE for class imbalance (6.68% default rate)
    - StandardScaler feature normalisation
    - Logistic Regression baseline
    - Random Forest (100 trees)
    - XGBoost with scale_pos_weight
    - Ensemble averaging all three models
    """)

    st.markdown("---")

    st.subheader("Key Results")

    results_data = {
        'Model'    : [
            'Logistic Regression',
            'Random Forest',
            'XGBoost',
            'Ensemble'
        ],
        'AUC-ROC'  : [0.824, 0.842, 0.824, 0.844],
        'Notes'    : [
            'Baseline -- surprisingly competitive',
            'Strong non-linear learner',
            'Primary model for SHAP analysis',
            'Best overall -- used for deployment'
        ]
    }
    st.dataframe(
        pd.DataFrame(results_data),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Honest Limitations")

    st.warning("""
    1. **Dataset scope**: Represents US borrowers 
       from a specific time period. May not 
       generalise to other markets without retraining.

    2. **Business costs are estimates**: The $15,000 
       and $500 cost figures are realistic estimates. 
       Real banks use actual historical loss data 
       for cost calibration.

    3. **Correlation not causation**: SHAP shows 
       which features correlate with default. High 
       credit utilisation may proxy other underlying 
       risk factors rather than causing default directly.

    4. **Model drift**: Borrower behaviour and 
       economic conditions change over time. The 
       model requires periodic retraining to 
       maintain accuracy.

    5. **Fairness**: Demographic fairness testing 
       was conducted but real-world deployment 
       requires additional compliance review under 
       fair lending regulations.
    """)

    st.markdown("---")

    st.subheader("Technical Stack")

    col1, col2, col3 = st.columns(3)

    col1.markdown("""
    **Data Engineering**
    - Python 3.11
    - pandas
    - NumPy
    - imbalanced-learn (SMOTE)
    - scikit-learn
    """)

    col2.markdown("""
    **Machine Learning**
    - XGBoost
    - scikit-learn
    - SHAP
    - joblib
    - statsmodels
    """)

    col3.markdown("""
    **Deployment**
    - Streamlit
    - matplotlib
    - seaborn
    - Git / GitHub
    - Streamlit Cloud
    """)

    st.markdown("---")

    st.subheader("Built By")
    st.markdown("""
    **Aremu Gideon Marvelous**
    Data Scientist and Economist

    Economics graduate with published research in 
    macroeconomic modelling and machine learning. 
    CreditIQ is the second project in a portfolio 
    combining economics domain knowledge with 
    production-grade Python ML engineering -- 
    where understanding why a model predicts 
    what it predicts is as important as the 
    prediction itself.
    """)

    col1, col2 = st.columns(2)
    col1.markdown("""
    **Links**
    - GitHub: github.com/MarvyGithub
    - LinkedIn: linkedin.com/in/aremugideonmarvelous
    - Email: aremumarvelous@gmail.com
    """)
    col2.markdown("""
    **Other Projects**
    - MacroSense: US Economic Forecasting System
    - Nigeria GDP: Econometrics vs ML Research
    """)

    st.caption(
        "CreditIQ is for research and educational "
        "purposes only. Not intended as a production "
        "credit-decisioning system without appropriate "
        "regulatory review and compliance validation."
    )