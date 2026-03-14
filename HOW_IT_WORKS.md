# 🔍 How This ML Project Works - Complete Technical Guide

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Risk Classification System](#risk-classification-system)
3. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
4. [Feature Engineering](#feature-engineering)
5. [Model Training Process](#model-training-process)
6. [SHAP Explainability](#shap-explainability)
7. [Top Contributing Factors](#top-contributing-factors)
8. [Visualizations Explained](#visualizations-explained)
9. [Recommendation System](#recommendation-system)
10. [Technologies & Libraries](#technologies--libraries)

---

## 🎯 Project Overview

This is an **end-to-end Machine Learning system** that predicts whether a loan applicant will default on their loan. The system provides:
- **Binary Prediction**: Will default (1) or Won't default (0)
- **Probability Score**: 0-100% chance of default
- **Risk Classification**: LOW / MEDIUM / HIGH risk level
- **Explainability**: Why the model made this prediction (using SHAP)
- **Recommendations**: What action to take based on risk level

---

## 🚨 Risk Classification System

### How We Determine Risk Level

The risk classification is **NOT based on the binary prediction** (0 or 1), but on the **default probability**.

#### The Formula:

```python
# Step 1: Model predicts probability
probabilities = model.predict_proba(input_data)
default_probability = probabilities[1]  # Probability of class 1 (Default)

# Step 2: Classify based on probability thresholds
if default_probability >= 0.15:      # 15% or higher
    risk_level = 'HIGH RISK'
elif default_probability >= 0.08:    # 8-15%
    risk_level = 'MEDIUM RISK'
else:                                 # Below 8%
    risk_level = 'LOW RISK'
```

#### Why These Specific Thresholds?

| Threshold | Reason |
|-----------|--------|
| **15% for HIGH** | - Industry standard: Banks reject loans >10-15% default risk<br>- 3.4x higher than our baseline (4.4%)<br>- Represents unacceptable risk level |
| **8% for MEDIUM** | - 1.8x the baseline risk<br>- Elevated risk requiring conditions<br>- Common approval-with-conditions zone |
| **<8% for LOW** | - Near or below baseline risk<br>- Acceptable for standard approval<br>- Safe lending territory |

#### Real Example:

**Input:**
- Unemployed person
- Income: $800/month
- Loan requested: $400,000
- Credit score: 310
- 40 days past due
- 49% late payment history

**Output:**
- Default Probability: **22.9%**
- Binary Prediction: 0 (No Default) ← because 22.9% < 50% threshold
- Risk Level: **HIGH RISK** ← because 22.9% > 15% threshold ✅ **CORRECT!**

This is why we use **probability-based risk levels** instead of binary predictions for decision-making.

---

## 🧹 Data Preprocessing Pipeline

### Location: `src/data_preprocessing.py`

The preprocessing pipeline transforms raw loan application data into model-ready format.

### Step-by-Step Process:

#### 1. **Load Data**
```python
df = pd.read_csv('data/raw/loan_dataset.csv')
# Input: 5000 rows, 9 columns (Gender, EmploymentType, Income, LoanAmount, etc.)
```

#### 2. **Handle Missing Values**
```python
# Strategy: Drop rows with missing values
# Alternative strategies: mean imputation, median imputation, KNN imputation
df = df.dropna()
```

#### 3. **Encode Categorical Variables**
```python
from sklearn.preprocessing import LabelEncoder

# Gender: Male → 1, Female → 0
# EmploymentType: Full-Time → 0, Part-Time → 1, Self-Employed → 2, Unemployed → 3

for col in ['Gender', 'EmploymentType']:
    label_encoder = LabelEncoder()
    df[col] = label_encoder.fit_transform(df[col])
```

#### 4. **Normalize Numeric Features**
```python
from sklearn.preprocessing import StandardScaler

# Features to normalize: Income, LoanAmount, CreditScore, DaysPastDue, 
#                        LoanDuration, LatePaymentPercentage

scaler = StandardScaler()
# Formula: z = (x - mean) / standard_deviation
# Result: All features have mean=0, std=1

df[numeric_features] = scaler.fit_transform(df[numeric_features])
```

**Why normalize?**
- Income ranges from $500 to $15,000 (large scale)
- CreditScore ranges from 300 to 850 (medium scale)
- Gender is 0 or 1 (small scale)

Without normalization, the model would give too much weight to large-scale features.

#### 5. **Train-Test Split**
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 80% train, 20% test
    random_state=42,    # Reproducible results
    stratify=y          # Maintain class balance (4.4% default in both sets)
)
# Result: 4000 training samples, 1000 test samples
```

---

## 🔧 Feature Engineering

### Location: `src/feature_engineering.py`

Feature engineering creates **new features from existing ones** to help the model understand complex patterns.

### 6 New Features Created:

#### 1. **DebtToIncomeRatio**
```python
DebtToIncomeRatio = LoanAmount / Income
```
- **What it measures**: How much debt relative to income
- **Example**: $400,000 loan / $800 income = **500** (extremely high!)
- **Why it matters**: High ratio means borrower is over-leveraged
- **Good value**: < 3.0, **Bad value**: > 10.0

#### 2. **LoanPerMonth**
```python
LoanPerMonth = LoanAmount / LoanDuration
```
- **What it measures**: Monthly payment burden
- **Example**: $400,000 / 6 months = $66,667/month
- **Why it matters**: High monthly payments increase default risk
- **Good value**: < $1,000/month, **Bad value**: > $5,000/month

#### 3. **PaymentRiskScore** ⭐ (Most Important!)
```python
PaymentRiskScore = (LatePaymentPercentage / 100) * 0.7 + (DaysPastDue / 365) * 0.3
```
- **What it measures**: Combined payment behavior risk
- **Example**: (49% / 100) * 0.7 + (40 days / 365) * 0.3 = 0.343 + 0.033 = **0.376**
- **Why it matters**: Past payment behavior predicts future defaults
- **Weights**: 70% late payment history, 30% current delinquency
- **Range**: 0.0 (perfect) to 1.0 (terrible)
- **Good value**: < 0.10, **Bad value**: > 0.30

#### 4. **CreditScoreCategory**
```python
if credit_score < 580:
    category = 0  # Poor
elif credit_score < 670:
    category = 1  # Fair
elif credit_score < 740:
    category = 2  # Good
else:
    category = 3  # Excellent
```
- **What it measures**: Standardized credit quality buckets
- **Why it matters**: Captures non-linear credit score effects

#### 5. **HighRiskFlag**
```python
if (credit_score < 600 or days_past_due > 30 or late_payment_percentage > 20):
    high_risk_flag = 1
else:
    high_risk_flag = 0
```
- **What it measures**: Binary indicator of major red flags
- **Why it matters**: Quick screening for automatic rejection criteria

#### 6. **IncomeStability**
```python
IncomeStability = Income / LoanAmount
```
- **What it measures**: Income relative to loan size
- **Example**: $800 / $400,000 = **0.002** (very unstable!)
- **Why it matters**: Higher ratio means loan is more affordable
- **Good value**: > 0.3, **Bad value**: < 0.05

### Result:
**Input**: 8 features → **Output**: 14 features (8 original + 6 engineered)

---

## 🤖 Model Training Process

### Location: `src/train_model.py`

### Algorithm: Random Forest Classifier

#### Why Random Forest?

1. **Ensemble Method**: Combines 200 decision trees
2. **Handles Non-linearity**: Captures complex relationships
3. **Feature Importance**: Tells us which features matter most
4. **Robust**: Resistant to overfitting
5. **SHAP Compatible**: Works perfectly with SHAP explanations

### Model Configuration:

```yaml
n_estimators: 200           # Number of trees in the forest
max_depth: 10              # Maximum tree depth (prevents overfitting)
min_samples_split: 5       # Minimum samples to split a node
min_samples_leaf: 2        # Minimum samples in a leaf node
random_state: 42           # For reproducibility
class_weight: balanced     # Handle 95.6% vs 4.4% class imbalance
```

### Training Steps:

#### 1. **Build the Model**
```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

#### 2. **Train the Model**
```python
model.fit(X_train, y_train)
# X_train: 4000 samples × 14 features
# y_train: 4000 labels (0 or 1)
# Training time: ~2-5 seconds
```

#### 3. **Evaluate Performance**
```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

accuracy = accuracy_score(y_test, predictions)      # 96.5%
precision = precision_score(y_test, predictions)    # 84.6%
recall = recall_score(y_test, predictions)          # 25.0%
f1 = f1_score(y_test, predictions)                  # 38.6%
roc_auc = roc_auc_score(y_test, probabilities[:, 1])  # 90.6%
```

**What These Metrics Mean:**

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Accuracy** | 96.5% | Correctly classifies 965 out of 1000 loans |
| **Precision** | 84.6% | When predicting "Default", correct 85% of the time |
| **Recall** | 25.0% | Only catches 25% of actual defaults (area for improvement!) |
| **F1-Score** | 38.6% | Harmonic mean of precision and recall |
| **ROC-AUC** | 90.6% | Excellent ability to separate classes |

#### 4. **Cross-Validation**
```python
from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(model, X_train, y_train, cv=5)
# 5-fold cross-validation
# Scores: [96.37%, 96.88%, 96.13%, 96.37%, 96.00%]
# Mean: 96.35% ± 0.60%
```

#### 5. **Extract Feature Importance**
```python
feature_importances = model.feature_importances_
# Returns importance score for each of 14 features
# Sum = 1.0 (100%)
```

**Top 5 Most Important Features:**
1. LatePaymentPercentage: 14.35%
2. PaymentRiskScore: 13.97%
3. CreditScore: 12.94%
4. EmploymentType: 10.53%
5. Income: 10.27%

#### 6. **Save Model**
```python
import joblib

model_data = {
    'model': model,
    'feature_names': feature_names,
    'metadata': {
        'accuracy': accuracy,
        'training_date': datetime.now()
    }
}

joblib.dump(model_data, 'models/random_forest_model.pkl')
```

---

## 🔍 SHAP Explainability

### Location: `src/shap_explainer.py`

SHAP (SHapley Additive exPlanations) answers the question: **"Why did the model make this prediction?"**

### What is SHAP?

SHAP assigns each feature a **contribution value** showing how much it pushed the prediction higher or lower.

### How SHAP Works:

#### 1. **Base Value (Expected Value)**
```python
base_value = model.predict_proba(X_train).mean(axis=0)[1]
# Base value ≈ 0.044 (4.4%)
# This is the average prediction across all training data
```

**Interpretation**: If we knew NOTHING about an applicant, we'd predict 4.4% default probability (the dataset average).

#### 2. **SHAP Values Calculation**
```python
import shap

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
# Shape: [1000 samples, 14 features, 2 classes]
```

For each feature, SHAP calculates: **"How much does this feature value change the prediction from the base value?"**

#### 3. **Example Prediction Breakdown**

**Applicant Data:**
- Income: $800 (normalized: -1.2)
- LoanAmount: $400,000 (normalized: +2.5)
- CreditScore: 310 (normalized: -1.5)
- PaymentRiskScore: 0.376
- ... (10 more features)

**SHAP Values:**
```
Base Value (Expected):           4.4%

Feature Contributions:
+ PaymentRiskScore (0.376):     +8.5%  ← Increases risk significantly!
+ DebtToIncomeRatio (500):      +4.2%  ← Way too high!
+ CreditScore (310):            +3.1%  ← Very poor credit
+ EmploymentType (Unemployed):  +2.3%  ← No income stability
+ Income ($800):                +0.8%  ← Very low income
- LatePaymentPercentage (49%):  +0.0%  ← Already in PaymentRiskScore
... (more features)

Final Prediction:               4.4% + 18.5% = 22.9%
```

**The Formula:**
```
Prediction = Base Value + Sum(SHAP Values)
22.9% = 4.4% + 8.5% + 4.2% + 3.1% + 2.3% + 0.8% + ...
```

### Where SHAP is Used:

#### In the Dashboard:
- **Not directly shown** (feature importance is shown instead)
- SHAP values are calculated internally but simplified for user display

#### In the Output Files:
1. **`outputs/shap_summary.png`**: Global feature importance (beeswarm plot)
2. **`outputs/shap_bar_plot.png`**: Average absolute SHAP values
3. **`outputs/shap_waterfall.png`**: Single prediction breakdown
4. **`outputs/shap_force_plot.html`**: Interactive explanation

---

## 📊 Top Contributing Factors

### How They're Calculated

When you see the "Top Contributing Factors" table in the dashboard:

| Feature | Value | Importance | Impact |
|---------|-------|------------|--------|
| PaymentRiskScore | 0.376 | 0.1397 | ↑ Increases Risk |
| DebtToIncomeRatio | 2.450 | 0.0721 | ↑ Increases Risk |
| CreditScore | -1.523 | 0.1294 | ↑ Increases Risk |

### Column Explanations:

#### **Feature**
The name of the input variable or engineered feature.

#### **Value** (Normalized)
The actual value **after normalization**.

```python
# Example: Income = $800
normalized_income = (800 - 2000) / 3000 = -0.4
```

- **Negative values**: Below average
- **Zero**: Average
- **Positive values**: Above average

#### **Importance**
The Random Forest feature importance score (0.0 to 1.0).

```python
# Extracted from the trained model
importance = model.feature_importances_
# Sum of all importances = 1.0 (100%)
```

**What it means:**
- **0.1397 (13.97%)**: This feature is responsible for 13.97% of the model's decision-making power
- Higher importance = More influential in predictions

**Top 5 Features by Importance:**
1. LatePaymentPercentage: 14.35%
2. PaymentRiskScore: 13.97%
3. CreditScore: 12.94%
4. EmploymentType: 10.53%
5. Income: 10.27%

#### **Impact**
A simple indicator of the direction of effect.

```python
# Calculation
impact = "↑ Increases Risk" if (value * importance > 0) else "↓ Decreases Risk"
```

**This is a SIMPLIFICATION!** The actual impact uses SHAP values, but for dashboard simplicity, we show:
- **↑ Increases Risk**: This feature value pushes toward default
- **↓ Decreases Risk**: This feature value pushes toward no default

**Note**: This is approximate. For exact contributions, use SHAP waterfall plots.

---

## 📈 Visualizations Explained

### 1. **Feature Importance Bar Chart** (`outputs/feature_importance.png`)

**What it shows:**
- Random Forest feature importance scores
- Which features the model relies on most

**How to read:**
- Longer bar = More important feature
- Sum of all bars = 100%

**Why this graph:**
- Helps understand what drives the model's decisions
- Identifies which data to collect carefully
- Shows if engineered features are useful

---

### 2. **Confusion Matrix** (`outputs/confusion_matrix.png`)

**What it shows:**
```
               Predicted No Default  |  Predicted Default
Actual No Default:    954 (TN)       |      2 (FP)
Actual Default:        33 (FN)       |     11 (TP)
```

**Definitions:**
- **TN (True Negative)**: 954 - Correctly predicted "No Default"
- **TP (True Positive)**: 11 - Correctly predicted "Default"
- **FP (False Positive)**: 2 - Predicted "Default" but didn't default
- **FN (False Negative)**: 33 - Predicted "No Default" but did default ⚠️

**Why this graph:**
- Shows where the model makes mistakes
- FN (33) is concerning: Missing 75% of defaults!
- Suggests need for better recall (currently 25%)

**Color coding:**
- Darker blue = Higher count
- Diagonal (TN + TP) should be dark (correct predictions)

---

### 3. **ROC Curve** (`outputs/roc_curve.png`)

**What it shows:**
- Trade-off between True Positive Rate (TPR) and False Positive Rate (FPR)
- Model performance across all classification thresholds

**How to read:**
- X-axis: False Positive Rate (0-1)
- Y-axis: True Positive Rate (0-1)
- Curve closer to top-left = Better model
- **AUC = 0.9055** (90.55%) - Excellent!

**Why this graph:**
- AUC > 0.9 means excellent discrimination ability
- Shows model can separate defaults from non-defaults well
- Benchmark: Random guessing = 0.5, Perfect = 1.0

---

### 4. **Precision-Recall Curve** (`outputs/precision_recall_curve.png`)

**What it shows:**
- Trade-off between Precision and Recall
- Especially important for imbalanced datasets (4.4% default rate)

**How to read:**
- X-axis: Recall (0-1)
- Y-axis: Precision (0-1)
- Higher curve = Better model

**Why this graph:**
- More informative than ROC for imbalanced data
- Shows we have high precision (84.6%) but low recall (25%)
- Indicates model is conservative (prefers false negatives over false positives)

---

### 5. **Feature Contribution Bar Chart** (Dashboard - Colored)

**What it shows:**
- Top 5 normalized feature values
- Color-coded by risk impact

**Color Legend:**
- 🟢 **Green (Negative values)**: Feature decreases default risk
  - Example: High income = -0.8 (below average because normalized)
- 🟡 **Yellow (Near zero)**: Neutral impact
- 🔴 **Red (Positive values)**: Feature increases default risk
  - Example: High PaymentRiskScore = +0.376

**Why this graph:**
- Visual representation of applicant's risk profile
- Easy to spot red flags
- Helps explain the prediction visually

---

### 6. **Default Probability Gauge** (Dashboard)

**What it shows:**
- Real-time default probability visualization
- Risk zones clearly marked

**Color Zones:**
- 🟢 **Green (0-8%)**: LOW RISK zone
- 🟡 **Orange (8-15%)**: MEDIUM RISK zone
- 🔴 **Red (15-100%)**: HIGH RISK zone

**Needle position:**
- Shows exact probability (e.g., 22.9%)
- Instantly communicates risk level

**Why this graph:**
- Intuitive speedometer-style visualization
- Clear visual separation of risk zones
- Non-technical users can understand immediately

---

### 7. **SHAP Summary Plot** (`outputs/shap_summary.png`)

**What it shows:**
- Distribution of SHAP values for all features across all predictions
- Global model behavior

**How to read:**
- Each dot = One prediction
- Left side (negative): Feature decreases default probability
- Right side (positive): Feature increases default probability
- Color: Red = High feature value, Blue = Low feature value

**Example:**
- PaymentRiskScore:
  - Red dots (high values) → Right side (increases default risk)
  - Blue dots (low values) → Left side (decreases default risk)

**Why this graph:**
- Shows how features affect predictions globally
- Identifies feature interactions
- Most comprehensive SHAP visualization

---

### 8. **SHAP Waterfall Plot** (`outputs/shap_waterfall.png`)

**What it shows:**
- Single prediction explanation
- Shows how we get from base value (4.4%) to final prediction

**How to read:**
```
E[f(x)] = 0.044                      ← Base value (4.4%)
+ PaymentRiskScore = +0.085          ← Adds 8.5%
+ DebtToIncomeRatio = +0.042         ← Adds 4.2%
+ CreditScore = +0.031               ← Adds 3.1%
...
= f(x) = 0.229                       ← Final prediction (22.9%)
```

**Why this graph:**
- Most interpretable SHAP visualization
- Shows exact contribution of each feature
- Provides complete explanation of one prediction

---

### 9. **SHAP Force Plot** (`outputs/shap_force_plot.html`)

**What it shows:**
- Interactive HTML visualization
- Features pushing toward default (red) vs no default (blue)

**How to read:**
- Base value in center
- Red arrows push right (toward default)
- Blue arrows push left (toward no default)
- Arrow width = Magnitude of contribution

**Why this graph:**
- Interactive (hover for values)
- Visual representation of feature "forces"
- Can be embedded in reports

---

## 💡 Recommendation System

### Location: `app/streamlit_app.py` (lines 350-395)

### How Recommendations Are Generated

Recommendations are **DYNAMIC** - they change based on the default probability and risk level.

```python
default_prob = result['probability_default']

if default_prob >= 0.15:  # HIGH RISK
    recommendation = """
    **⚠️ HIGH RISK - Loan Default Likely**
    
    Recommendations:
    - ❌ REJECT or require substantial additional collateral
    - Request a creditworthy co-signer
    - Reduce loan amount significantly (50%+ reduction recommended)
    - Extend loan duration to lower monthly payments
    - Require improvement in credit score before reapplying
    - Consider debt consolidation first
    """
    
elif default_prob >= 0.08:  # MEDIUM RISK
    recommendation = """
    **⚡ MEDIUM RISK - Conditional Approval**
    
    Recommendations:
    - ⚠️ APPROVE WITH CONDITIONS
    - Require additional collateral or co-signer
    - Implement stricter payment terms
    - Consider reducing loan amount by 20-30%
    - Monitor payment history closely
    - Offer financial counseling resources
    """
    
else:  # LOW RISK
    recommendation = """
    **✅ LOW RISK - Loan Approval Recommended**
    
    Applicant shows good indicators:
    - ✓ Stable financial profile
    - ✓ Good credit history
    - ✓ Low default probability
    - ✓ Standard loan terms applicable
    - Proceed with normal approval process
    """
```

### Are Recommendations Static?

**NO! They are completely dynamic:**

1. **Based on probability**: 22.9% gets HIGH RISK warnings, 10% gets MEDIUM RISK warnings
2. **Personalized severity**: Higher probability = More severe recommendations
3. **Actionable**: Specific steps (reduce loan amount, require co-signer, etc.)
4. **Real-time**: Change instantly when you modify input parameters

### Example Scenarios:

| Scenario | Probability | Risk Level | Recommendation |
|----------|-------------|------------|----------------|
| Good applicant:<br>- Income: $8,000<br>- Loan: $30,000<br>- Credit: 750 | 3.2% | LOW RISK | ✅ Approve with standard terms |
| Moderate applicant:<br>- Income: $3,000<br>- Loan: $40,000<br>- Credit: 550 | 11.5% | MEDIUM RISK | ⚡ Conditional approval with collateral |
| Poor applicant:<br>- Income: $800<br>- Loan: $400,000<br>- Credit: 310 | 22.9% | HIGH RISK | ❌ Reject or 50% loan reduction |

---

## 🛠️ Technologies & Libraries

### Core Technologies:

| Technology | Version | Purpose |
|------------|---------|---------|
| **Python** | 3.9+ | Programming language |
| **Jupyter** | 1.0.0 | Interactive notebooks |
| **Streamlit** | 1.26.0 | Web dashboard framework |

### Machine Learning:

| Library | Version | Purpose |
|---------|---------|---------|
| **scikit-learn** | 1.3.0 | ML algorithms, preprocessing, metrics |
| **Random Forest** | Built-in | Classification algorithm |
| **SHAP** | 0.42.1 | Model explainability |
| **joblib** | 1.3.2 | Model serialization |

### Data Processing:

| Library | Version | Purpose |
|---------|---------|---------|
| **pandas** | 2.0.3 | Data manipulation and analysis |
| **numpy** | 1.24.3 | Numerical computing |
| **PyYAML** | 6.0.1 | Configuration file parsing |

### Visualization:

| Library | Version | Purpose |
|---------|---------|---------|
| **matplotlib** | 3.7.2 | Static plotting |
| **seaborn** | 0.12.2 | Statistical visualizations |
| **plotly** | 5.16.1 | Interactive charts (gauge, bars) |
| **SHAP plots** | 0.42.1 | SHAP-specific visualizations |

### Development:

| Tool | Purpose |
|------|---------|
| **Git** | Version control |
| **VS Code** | Code editor |
| **PowerShell** | Terminal/CLI |

---

## 🔄 Complete Workflow Summary

### 1️⃣ Data Generation
```
generate_dataset.py → 5000 loan records → data/raw/loan_dataset.csv
```

### 2️⃣ Preprocessing
```
DataPreprocessor:
- Load CSV
- Handle missing values (dropna)
- Encode categories (LabelEncoder)
- Normalize numerics (StandardScaler)
- Train-test split (80/20)
→ data/processed/cleaned_data.csv
```

### 3️⃣ Feature Engineering
```
FeatureEngineer:
- Create DebtToIncomeRatio
- Create LoanPerMonth
- Create PaymentRiskScore
- Create CreditScoreCategory
- Create HighRiskFlag
- Create IncomeStability
→ 8 features become 14 features
```

### 4️⃣ Model Training
```
ModelTrainer:
- Build RandomForestClassifier (200 trees, max_depth=10)
- Train on 4000 samples
- Cross-validate (5-fold)
- Evaluate on 1000 test samples
- Extract feature importance
→ models/random_forest_model.pkl
```

### 5️⃣ Evaluation & Visualization
```
Visualizer:
- Plot feature importance → outputs/feature_importance.png
- Plot confusion matrix → outputs/confusion_matrix.png
- Plot ROC curve (AUC=90.6%) → outputs/roc_curve.png
- Plot PR curve → outputs/precision_recall_curve.png
```

### 6️⃣ SHAP Explanation
```
SHAPExplainer:
- Initialize TreeExplainer
- Calculate SHAP values
- Plot summary → outputs/shap_summary.png
- Plot waterfall → outputs/shap_waterfall.png
- Plot force (HTML) → outputs/shap_force_plot.html
```

### 7️⃣ Prediction & Dashboard
```python
User Input (Streamlit):
- Enter applicant data
- Engineer features automatically
- Normalize values

LoanPredictor:
- Load model
- Predict probability → e.g., 22.9%
- Classify risk:
  * 22.9% >= 15% → HIGH RISK
- Get feature importance
- Return top 5 contributing factors

Dashboard Display:
- Show risk level (⚠️ HIGH RISK)
- Show probability (22.9%)
- Show gauge (red zone)
- Show top factors table
- Show colored bar chart
- Generate dynamic recommendation (REJECT)
```

---

## 📊 Key Formulas Reference

### Risk Classification:
```python
if probability >= 0.15: → HIGH RISK
elif probability >= 0.08: → MEDIUM RISK  
else: → LOW RISK
```

### Engineered Features:
```python
DebtToIncomeRatio = LoanAmount / Income
LoanPerMonth = LoanAmount / LoanDuration
PaymentRiskScore = (LatePayment% / 100) * 0.7 + (DaysPastDue / 365) * 0.3
IncomeStability = Income / LoanAmount
```

### Normalization:
```python
normalized_value = (value - mean) / std_deviation
```

### SHAP Prediction:
```python
final_prediction = base_value + sum(shap_values)
```

---

## 🎓 Summary

This ML project is a **complete production-ready system** that:

1. ✅ **Preprocesses** raw data automatically
2. ✅ **Engineers** 6 intelligent features
3. ✅ **Trains** a 96.5% accurate Random Forest model
4. ✅ **Explains** predictions using SHAP
5. ✅ **Classifies** risk using probability thresholds (not binary)
6. ✅ **Visualizes** performance with 9 charts
7. ✅ **Recommends** actions dynamically
8. ✅ **Deploys** via interactive Streamlit dashboard

**Everything is connected**: Raw data → Preprocessing → Feature Engineering → Training → Evaluation → SHAP → Prediction → Risk Classification → Recommendations → User Interface

**Every decision is explainable**: We can trace why someone with $800 income requesting $400K gets HIGH RISK (22.9% probability, driven by PaymentRiskScore 0.376, DebtToIncomeRatio 500, etc.)

---

## 📞 Quick Reference

**Start Dashboard**: `streamlit run app/streamlit_app.py`  
**Run Pipeline**: `python run_pipeline.py`  
**Open Notebook**: `jupyter notebook notebooks/exploration.ipynb`  
**View Outputs**: Check `outputs/` folder for all visualizations  
**Model Location**: `models/random_forest_model.pkl`  
**Configuration**: `config.yaml`

---

*Document created: March 11, 2026*  
*Last updated: March 11, 2026*
