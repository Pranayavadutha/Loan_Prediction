# 🚀 Quick Start Guide

## Get Started in 3 Minutes!

### Step 1: Install Dependencies (30 seconds)

```bash
pip install -r requirements.txt
```

### Step 2: Run Complete Pipeline (2 minutes)

```bash
python run_pipeline.py
```

This will automatically:
- ✅ Generate sample dataset (5000 loan applications)
- ✅ Preprocess data
- ✅ Engineer features
- ✅ Train Random Forest model
- ✅ Evaluate performance
- ✅ Generate visualizations
- ✅ Create SHAP explanations
- ✅ Save trained model

### Step 3: Launch Dashboard (30 seconds)

```bash
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## 🎯 What You'll Get

### 1. Trained ML Model
- File: `models/random_forest_model.pkl`
- Accuracy: ~85%+
- ROC-AUC: ~91%+

### 2. Visualizations
- Feature importance chart
- Confusion matrix
- ROC curve
- SHAP summary plots
- SHAP force plots

### 3. Interactive Dashboard
- Real-time predictions
- Risk assessment
- Explainable AI insights

---

## 📝 Alternative: Step-by-Step

If you prefer manual control:

### 1. Generate Dataset

```bash
python generate_dataset.py
```

### 2. Train Model

```bash
python src/train_model.py
```

### 3. Generate SHAP Explanations

```bash
python src/shap_explainer.py
```

### 4. Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## 🔍 Explore the Notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

The notebook includes:
- Data exploration
- Feature engineering
- Model training
- SHAP analysis
- Visualizations

---

## 💡 Quick Examples

### Predict Single Applicant

```python
from src.predict import LoanPredictor

predictor = LoanPredictor()

applicant = {
    'Income': 5000,
    'LoanAmount': 50000,
    'CreditScore': 650,
    'DaysPastDue': 10,
    'LoanDuration': 60,
    'LatePaymentPercentage': 15
}

result = predictor.predict(applicant)
print(f"Prediction: {result['prediction_label']}")
print(f"Risk: {result['risk_level']}")
```

### Generate SHAP Plot

```python
from src.shap_explainer import SHAPExplainer

explainer = SHAPExplainer()
explainer.plot_summary(X_test)
```

---

## 🎨 Dashboard Features

The Streamlit dashboard provides:

1. **Input Form**
   - Personal information
   - Financial details
   - Credit history

2. **Prediction Results**
   - Default/No Default
   - Probability score
   - Risk gauge

3. **Explanations**
   - Top contributing features
   - Feature importance charts
   - Recommendations

---

## ⚡ Performance Expectations

- Dataset generation: ~5 seconds
- Model training: ~30 seconds
- SHAP analysis: ~20 seconds
- Dashboard startup: ~10 seconds

**Total time: ~2 minutes**

---

## 📊 Expected Results

```
Model Performance:
  • Accuracy:  85-90%
  • Precision: 80-85%
  • Recall:    78-83%
  • F1-Score:  79-84%
  • ROC-AUC:   90-95%
```

---

## ❓ Troubleshooting

### Issue: Module not found

```bash
pip install -r requirements.txt
```

### Issue: Model not found

```bash
python src/train_model.py
```

### Issue: Dataset not found

```bash
python generate_dataset.py
```

### Issue: Port already in use (Streamlit)

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

---

## 🎯 What's Next?

After completing the quick start:

1. **Explore the Code**
   - Check `src/` for all modules
   - Review `config.yaml` for settings

2. **Customize**
   - Modify model parameters
   - Add new features
   - Try different algorithms

3. **Deploy**
   - Create REST API
   - Deploy to cloud
   - Build mobile app

---

## 📚 Documentation

- Full README: `README.md`
- Code documentation: Inline comments
- Configuration: `config.yaml`

---

## 🤝 Need Help?

- Check `README.md` for detailed documentation
- Review code comments
- Open an issue on GitHub

---

**Ready? Let's go! 🚀**

```bash
python run_pipeline.py
```
