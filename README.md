# 💰 Loan Risk Prediction with Explainable AI

A complete end-to-end Machine Learning system that predicts loan default risk using **Random Forest** and explains predictions using **SHAP (SHapley Additive exPlanations)**.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green.svg)
![SHAP](https://img.shields.io/badge/XAI-SHAP-orange.svg)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)

---

## 🎯 Project Overview

This project builds a professional machine learning system to predict whether a borrower will default on a loan. It includes:

- ✅ **Data Preprocessing** - Handle missing values, encode categorical features, normalize numeric data
- ✅ **Feature Engineering** - Create derived features for better predictions
- ✅ **Random Forest Model** - Train a high-performance classifier
- ✅ **Model Evaluation** - Comprehensive metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- ✅ **SHAP Explainability** - Understand why the model makes specific predictions
- ✅ **Interactive Dashboard** - Streamlit web app for real-time predictions
- ✅ **Visualizations** - Feature importance, ROC curves, SHAP plots

---

## 📂 Project Structure

```
Loan_Prediction/
│
├── data/
│   ├── raw/
│   │   └── loan_dataset.csv          # Original dataset
│   └── processed/
│       └── cleaned_data.csv           # Preprocessed data
│
├── notebooks/
│   └── exploration.ipynb              # Jupyter notebook for analysis
│
├── src/
│   ├── data_preprocessing.py          # Data cleaning & preprocessing
│   ├── feature_engineering.py         # Feature creation & selection
│   ├── train_model.py                 # Model training & evaluation
│   ├── predict.py                     # Prediction module
│   ├── shap_explainer.py              # SHAP explainability
│   └── visualization.py               # Visualization tools
│
├── models/
│   └── random_forest_model.pkl        # Trained model
│
├── app/
│   └── streamlit_app.py               # Interactive web dashboard
│
├── outputs/
│   ├── predictions.csv                # Prediction results
│   ├── feature_importance.png         # Feature importance chart
│   ├── shap_summary.png               # SHAP summary plot
│   ├── shap_force_plot.html           # SHAP force plot
│   ├── roc_curve.png                  # ROC curve
│   └── confusion_matrix.png           # Confusion matrix
│
├── requirements.txt                   # Python dependencies
├── config.yaml                        # Configuration file
├── generate_dataset.py                # Dataset generator
└── README.md                          # This file
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd Loan_Prediction

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Sample Dataset

```bash
python generate_dataset.py
```

This creates `data/raw/loan_dataset.csv` with 5000 loan applications.

### 3. Train the Model

```bash
python src/train_model.py
```

This will:
- Load and preprocess the data
- Engineer features
- Train Random Forest model
- Evaluate performance
- Save model to `models/random_forest_model.pkl`

### 4. Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open your browser to `http://localhost:8501`

---

## 📊 Dataset Features

| Feature               | Description                      | Type       |
|-----------------------|----------------------------------|------------|
| Gender                | Male/Female                      | Categorical|
| EmploymentType        | Full-Time/Part-Time/Self-Employed| Categorical|
| Income                | Monthly income ($)               | Numeric    |
| LoanAmount            | Requested loan amount ($)        | Numeric    |
| CreditScore           | Credit score (300-850)           | Numeric    |
| DaysPastDue           | Days late on payments            | Numeric    |
| LoanDuration          | Loan duration (months)           | Numeric    |
| LatePaymentPercentage | % of late payments               | Numeric    |
| **Default**           | **Target: 0=No, 1=Yes**          | **Binary** |

---

## 🤖 Model Architecture

### Pipeline

```
Raw Data
   ↓
Data Preprocessing (cleaning, encoding, normalization)
   ↓
Feature Engineering (create derived features)
   ↓
Random Forest Classifier (200 estimators, max_depth=10)
   ↓
Model Evaluation (accuracy, precision, recall, F1, ROC-AUC)
   ↓
SHAP Explainability (global & local explanations)
   ↓
Predictions + Visualizations
```

### Model Configuration

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

---

## 📈 Usage Examples

### Example 1: Train Model

```python
from src.train_model import ModelTrainer
from src.data_preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer

# Preprocess data
preprocessor = DataPreprocessor()
X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()

# Engineer features
engineer = FeatureEngineer()
X_train_eng, X_test_eng = engineer.engineer_features_pipeline(
    X_train, X_test, y_train
)

# Train model
trainer = ModelTrainer()
model, metrics = trainer.train_pipeline(
    X_train_eng, X_test_eng, y_train, y_test
)

print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
```

### Example 2: Make Predictions

```python
from src.predict import LoanPredictor

# Initialize predictor
predictor = LoanPredictor()

# Predict for a single applicant
applicant = {
    'Gender': 1,  # Male
    'Income': 5000,
    'LoanAmount': 50000,
    'CreditScore': 650,
    'DaysPastDue': 10,
    'LoanDuration': 60,
    'LatePaymentPercentage': 15,
    'EmploymentType': 0  # Full-Time
}

result = predictor.explain_prediction(applicant)

print(f"Prediction: {result['prediction_label']}")
print(f"Default Probability: {result['probability_default']:.2%}")
print(f"Risk Level: {result['risk_level']}")
```

### Example 3: Generate SHAP Explanations

```python
from src.shap_explainer import SHAPExplainer

# Initialize explainer
explainer = SHAPExplainer()

# Generate all SHAP visualizations
explainer.generate_all_plots(X_test, sample_index=0)
```

### Example 4: Create Visualizations

```python
from src.visualization import Visualizer

# Initialize visualizer
visualizer = Visualizer()

# Create performance dashboard
visualizer.create_performance_dashboard(
    y_test, y_pred, y_pred_proba, importance_df
)
```

---

## 🔍 SHAP Explainability

### What is SHAP?

SHAP (SHapley Additive exPlanations) explains model predictions by calculating the contribution of each feature.

### Global Explanation

Shows which features are most important overall:

```python
# SHAP summary plot
explainer.plot_summary(X_test)
```

### Local Explanation

Explains why a specific prediction was made:

```python
# SHAP force plot for individual prediction
explainer.plot_force(X_test, sample_index=0)
```

### Example Output

```
Prediction: DEFAULT RISK = HIGH

Top Contributing Features:
  • Late Payment Percentage: 45% ↑ Increases risk
  • Days Past Due: 30 days ↑ Increases risk
  • Credit Score: 580 ↑ Increases risk
  • Debt-to-Income Ratio: 4.2 ↑ Increases risk
  • Employment Type: Part-Time ↑ Increases risk
```

---

## 📊 Performance Metrics

The model is evaluated using multiple metrics:

| Metric     | Description                              | Target  |
|------------|------------------------------------------|---------|
| Accuracy   | Overall correct predictions              | > 0.80  |
| Precision  | Correct positive predictions             | > 0.75  |
| Recall     | True positives detected                  | > 0.70  |
| F1-Score   | Harmonic mean of precision & recall      | > 0.75  |
| ROC-AUC    | Area under ROC curve                     | > 0.85  |

### Example Results

```
Accuracy:  0.8542 (85.42%)
Precision: 0.8123 (81.23%)
Recall:    0.7845 (78.45%)
F1-Score:  0.7982 (79.82%)
ROC-AUC:   0.9156 (91.56%)
```

---

## 🎨 Streamlit Dashboard

The interactive dashboard allows you to:

1. **Input loan application details**
   - Personal information (gender, employment)
   - Financial information (income, loan amount, duration)
   - Credit information (score, payment history)

2. **View predictions**
   - Default/No Default prediction
   - Probability score
   - Risk level (HIGH/LOW)

3. **Understand results**
   - Top contributing features
   - Feature importance visualization
   - Risk gauge

### Screenshot

```
┌─────────────────────────────────────────┐
│  Loan Risk Prediction System            │
│  Powered by ML & Explainable AI          │
├─────────────────────────────────────────┤
│                                          │
│  🎯 Prediction: HIGH RISK                │
│  📊 Default Probability: 78%             │
│  💯 Confidence: 89%                      │
│                                          │
│  🔍 Top Contributing Factors:            │
│    • Late Payment %: 45%                 │
│    • Credit Score: 580                   │
│    • Days Past Due: 30                   │
│                                          │
│  💡 Recommendation:                      │
│    ⚠️ Loan Default Likely                │
│    Consider additional collateral        │
└─────────────────────────────────────────┘
```

---

## 🛠️ Configuration

Edit `config.yaml` to customize:

```yaml
# Model parameters
model:
  n_estimators: 200
  max_depth: 10
  random_state: 42

# Training parameters
training:
  test_size: 0.2
  random_state: 42

# Features
features:
  categorical:
    - Gender
    - EmploymentType
  numeric:
    - Income
    - LoanAmount
    - CreditScore
```

---

## 📦 Dependencies

Main libraries:

- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning
- **matplotlib** - Plotting
- **seaborn** - Statistical visualization
- **shap** - Model explainability
- **streamlit** - Web dashboard
- **plotly** - Interactive charts
- **joblib** - Model persistence

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## 🔬 Advanced Usage

### Custom Dataset

Replace `data/raw/loan_dataset.csv` with your own dataset. Ensure it has the required columns.

### Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5,
    scoring='roc_auc'
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
```

### Batch Predictions

```python
# Predict for multiple applicants
predictions_df = predictor.predict_batch(
    input_data=df_new_applicants,
    output_path='outputs/predictions.csv'
)
```

---

## 📝 Project Workflow

### Step-by-Step Guide

1. **Generate Dataset**
   ```bash
   python generate_dataset.py
   ```

2. **Explore Data**
   ```bash
   jupyter notebook notebooks/exploration.ipynb
   ```

3. **Train Model**
   ```bash
   python src/train_model.py
   ```

4. **Generate SHAP Explanations**
   ```bash
   python src/shap_explainer.py
   ```

5. **Create Visualizations**
   ```bash
   python src/visualization.py
   ```

6. **Launch Dashboard**
   ```bash
   streamlit run app/streamlit_app.py
   ```

---

## 🎯 Use Cases

- **Banks & Financial Institutions** - Assess loan application risk
- **Credit Bureaus** - Enhance credit scoring models
- **Fintech Companies** - Automate loan approval process
- **Risk Management** - Identify high-risk applicants
- **Regulatory Compliance** - Explainable AI for audits

---

## ⚠️ Important Notes

- This is a **demonstration project** for educational purposes
- Not intended as financial or investment advice
- Always validate models with domain experts before deployment
- Consider ethical implications of ML in lending decisions
- Ensure compliance with fair lending regulations

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📄 License

This project is for educational purposes. Feel free to use and modify.

---

## 🙏 Acknowledgments

- **SHAP** - For explainable AI framework
- **Scikit-learn** - For machine learning tools
- **Streamlit** - For easy dashboard creation
- **Random Forest** - For robust predictions

---

## 📧 Contact

For questions or suggestions, please open an issue.

---

## 🚀 Future Enhancements

- [ ] Add more ML models (XGBoost, LightGBM)
- [ ] Implement model monitoring & drift detection
- [ ] Create REST API using FastAPI
- [ ] Add automated retraining pipeline
- [ ] Deploy to cloud (AWS, Azure, GCP)
- [ ] Add A/B testing framework
- [ ] Implement fairness metrics
- [ ] Create mobile app

---

**Built with ❤️ using Python, Random Forest, and SHAP**

---

## 📚 References

1. SHAP Documentation: https://shap.readthedocs.io/
2. Scikit-learn: https://scikit-learn.org/
3. Streamlit: https://streamlit.io/
4. Random Forests: Breiman, L. (2001)

---

**Happy Predicting! 💰📊🤖**
