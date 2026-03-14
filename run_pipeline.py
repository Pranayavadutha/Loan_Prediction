"""
Main Execution Script
Runs the complete ML pipeline from data generation to model training
"""

import os
import sys
import codecs

# Set UTF-8 encoding for Windows console to avoid Unicode errors
if sys.platform == 'win32':
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, errors='replace')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, errors='replace')

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")


def main():
    """Run complete ML pipeline"""
    
    print_header("LOAN RISK PREDICTION - COMPLETE ML PIPELINE")
    
    # Step 1: Generate dataset
    print_header("STEP 1: Generating Sample Dataset")
    from generate_dataset import generate_loan_dataset
    
    if not os.path.exists('data/raw/loan_dataset.csv'):
        df = generate_loan_dataset(n_samples=5000)
    else:
        print("Dataset already exists. Skipping generation.")
        print("To regenerate, delete data/raw/loan_dataset.csv")
    
    # Step 2: Preprocess data
    print_header("STEP 2: Data Preprocessing")
    from src.data_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    # Step 3: Feature engineering
    print_header("STEP 3: Feature Engineering")
    from src.feature_engineering import FeatureEngineer
    
    engineer = FeatureEngineer()
    X_train_eng, X_test_eng = engineer.engineer_features_pipeline(
        X_train, X_test, y_train, select_features=False
    )
    
    # Step 4: Train model
    print_header("STEP 4: Model Training & Evaluation")
    from src.train_model import ModelTrainer
    
    trainer = ModelTrainer()
    model, metrics = trainer.train_pipeline(
        X_train_eng, X_test_eng, y_train, y_test, save=True
    )
    
    # Step 5: Generate visualizations
    print_header("STEP 5: Creating Visualizations")
    from src.visualization import Visualizer
    
    y_pred = model.predict(X_test_eng)
    y_pred_proba = model.predict_proba(X_test_eng)[:, 1]
    
    importance_df = trainer.get_feature_importance()
    
    visualizer = Visualizer()
    visualizer.create_performance_dashboard(
        y_test, y_pred, y_pred_proba, importance_df
    )
    
    # Step 6: Generate SHAP explanations
    print_header("STEP 6: Generating SHAP Explanations")
    from src.shap_explainer import SHAPExplainer
    
    explainer = SHAPExplainer()
    explainer.generate_all_plots(X_test_eng, sample_index=0)
    
    # Summary
    print_header("PIPELINE COMPLETED SUCCESSFULLY!")
    
    print("📊 Model Performance Summary:")
    print(f"  • Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  • Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"  • Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"  • F1-Score:  {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
    print(f"  • ROC-AUC:   {metrics['roc_auc']:.4f} ({metrics['roc_auc']*100:.2f}%)")
    
    print("\n📁 Generated Files:")
    print(f"  • Model: models/random_forest_model.pkl")
    print(f"  • Processed Data: data/processed/cleaned_data.csv")
    print(f"  • Feature Importance: outputs/feature_importance.png")
    print(f"  • Confusion Matrix: outputs/confusion_matrix.png")
    print(f"  • ROC Curve: outputs/roc_curve.png")
    print(f"  • SHAP Summary: outputs/shap_summary.png")
    print(f"  • SHAP Force Plot: outputs/shap_force_plot.html")
    
    print("\n🚀 Next Steps:")
    print(f"  1. View Jupyter Notebook: jupyter notebook notebooks/exploration.ipynb")
    print(f"  2. Launch Dashboard: streamlit run app/streamlit_app.py")
    print(f"  3. Make Predictions: python -c 'from src.predict import LoanPredictor; LoanPredictor()'")
    
    print("\n" + "="*70)
    print("  Thank you for using Loan Risk Prediction System!")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Pipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
