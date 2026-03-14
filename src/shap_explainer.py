"""
SHAP Explainer Module
Provides explainable AI insights using SHAP values
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import yaml
import os


class SHAPExplainer:
    """
    Explains model predictions using SHAP (SHapley Additive exPlanations)
    """
    
    def __init__(self, config_path='config.yaml', model_path=None):
        """
        Initialize SHAP explainer
        
        Args:
            config_path: Path to configuration file
            model_path: Path to trained model
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        if model_path is None:
            model_path = self.config['output']['model_path']
        
        self.model_path = model_path
        self.model = None
        self.feature_names = None
        self.explainer = None
        self.shap_values = None
        
        self.load_model()
    
    def load_model(self):
        """Load trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        print(f"Loading model from {self.model_path}...")
        model_data = joblib.load(self.model_path)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        
        print(f"✓ Model loaded successfully!")
    
    def initialize_explainer(self, X_background=None):
        """
        Initialize SHAP explainer
        
        Args:
            X_background: Background dataset for TreeExplainer (optional)
        """
        print("\n=== Initializing SHAP Explainer ===")
        
        # Use TreeExplainer for Random Forest
        self.explainer = shap.TreeExplainer(self.model)
        
        print("✓ SHAP TreeExplainer initialized")
    
    def calculate_shap_values(self, X):
        """
        Calculate SHAP values for dataset
        
        Args:
            X: Feature matrix
            
        Returns:
            SHAP values
        """
        if self.explainer is None:
            self.initialize_explainer()
        
        print("\n=== Calculating SHAP Values ===")
        print(f"Dataset shape: {X.shape}")
        
        # Calculate SHAP values
        self.shap_values = self.explainer.shap_values(X)
        
        # For binary classification, shap_values might be a list
        if isinstance(self.shap_values, list):
            # Use SHAP values for class 1 (Default)
            self.shap_values = self.shap_values[1]
        
        print(f"✓ SHAP values calculated: {self.shap_values.shape}")
        
        return self.shap_values
    
    def plot_summary(self, X, shap_values=None, max_display=10, save_path=None):
        """
        Create SHAP summary plot
        
        Args:
            X: Feature matrix
            shap_values: Precomputed SHAP values (optional)
            max_display: Maximum number of features to display
            save_path: Path to save plot (optional)
        """
        if shap_values is None:
            if self.shap_values is None:
                shap_values = self.calculate_shap_values(X)
            else:
                shap_values = self.shap_values
        
        print("\n=== Creating SHAP Summary Plot ===")
        
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values, 
            X, 
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        plt.title("SHAP Feature Importance Summary", fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.config['output']['shap_summary_path']
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=self.config['visualization']['dpi'], bbox_inches='tight')
        print(f"✓ SHAP summary plot saved to {save_path}")
        
        plt.close()
    
    def plot_force(self, X, sample_index=0, save_path=None):
        """
        Create SHAP force plot for a single prediction
        
        Args:
            X: Feature matrix
            sample_index: Index of sample to explain
            save_path: Path to save plot (optional)
        """
        if self.shap_values is None:
            self.calculate_shap_values(X)
        
        print(f"\n=== Creating SHAP Force Plot for Sample {sample_index} ===")
        
        # Get expected value (base value)
        expected_value = self.explainer.expected_value
        
        # For binary classification, expected_value might be a list/array
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        # Get SHAP values for the positive class (index 1) for binary classification
        shap_values_for_sample = self.shap_values[sample_index]
        if len(shap_values_for_sample.shape) > 1:
            shap_values_for_sample = shap_values_for_sample[:, 1]
        
        # Create force plot
        force_plot = shap.force_plot(
            base_value=expected_value,
            shap_values=shap_values_for_sample,
            features=X.iloc[sample_index] if hasattr(X, 'iloc') else X[sample_index],
            feature_names=self.feature_names,
            matplotlib=False
        )
        
        if save_path is None:
            save_path = self.config['output']['shap_force_path']
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        shap.save_html(save_path, force_plot)
        print(f"✓ SHAP force plot saved to {save_path}")
        
        return force_plot
    
    def plot_waterfall(self, X, sample_index=0, save_path=None):
        """
        Create SHAP waterfall plot for a single prediction
        
        Args:
            X: Feature matrix
            sample_index: Index of sample to explain
            save_path: Path to save plot
        """
        if self.shap_values is None:
            self.calculate_shap_values(X)
        
        print(f"\n=== Creating SHAP Waterfall Plot for Sample {sample_index} ===")
        
        # Get expected value
        expected_value = self.explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        # Get SHAP values for the positive class (index 1) for binary classification
        shap_values_for_sample = self.shap_values[sample_index]
        if len(shap_values_for_sample.shape) > 1:
            shap_values_for_sample = shap_values_for_sample[:, 1]
        
        # Create Explanation object
        shap_explanation = shap.Explanation(
            values=shap_values_for_sample,
            base_values=expected_value,
            data=X.iloc[sample_index].values if hasattr(X, 'iloc') else X[sample_index],
            feature_names=self.feature_names
        )
        
        plt.figure(figsize=(10, 8))
        shap.waterfall_plot(shap_explanation, show=False)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ SHAP waterfall plot saved to {save_path}")
        
        plt.close()
    
    def plot_bar(self, X, shap_values=None, max_display=10, save_path=None):
        """
        Create SHAP bar plot showing feature importance
        
        Args:
            X: Feature matrix
            shap_values: Precomputed SHAP values (optional)
            max_display: Maximum number of features to display
            save_path: Path to save plot
        """
        if shap_values is None:
            if self.shap_values is None:
                shap_values = self.calculate_shap_values(X)
            else:
                shap_values = self.shap_values
        
        print("\n=== Creating SHAP Bar Plot ===")
        
        plt.figure(figsize=(10, 6))
        shap.summary_plot(
            shap_values,
            X,
            feature_names=self.feature_names,
            plot_type="bar",
            max_display=max_display,
            show=False
        )
        plt.title("Mean SHAP Value (Feature Importance)", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ SHAP bar plot saved to {save_path}")
        
        plt.close()
    
    def explain_prediction(self, X, sample_index=0):
        """
        Provide detailed explanation for a single prediction
        
        Args:
            X: Feature matrix
            sample_index: Index of sample to explain
            
        Returns:
            Dictionary with explanation details
        """
        if self.shap_values is None:
            self.calculate_shap_values(X)
        
        print(f"\n=== Explaining Prediction for Sample {sample_index} ===")
        
        # Get feature values
        if hasattr(X, 'iloc'):
            sample = X.iloc[sample_index]
        else:
            sample = X[sample_index]
        
        # Get SHAP values for this sample (for positive class)
        sample_shap = self.shap_values[sample_index]
        if len(sample_shap.shape) > 1:
            sample_shap = sample_shap[:, 1]  # Use positive class for binary classification
        
        # Create explanation DataFrame
        explanation_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Value': sample.values if hasattr(sample, 'values') else sample,
            'SHAP_Value': sample_shap,
            'Abs_SHAP': np.abs(sample_shap)
        }).sort_values('Abs_SHAP', ascending=False)
        
        # Get expected value
        expected_value = self.explainer.expected_value
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]
        
        # Calculate prediction
        prediction_value = expected_value + sample_shap.sum()
        
        print("\n📊 Explanation Details:")
        print(f"  • Base Value (Expected): {expected_value:.4f}")
        print(f"  • SHAP Sum: {sample_shap.sum():.4f}")
        print(f"  • Final Prediction: {prediction_value:.4f}")
        
        print("\n🔍 Top Contributing Features:")
        for i, row in explanation_df.head(5).iterrows():
            direction = "↑ Increases" if row['SHAP_Value'] > 0 else "↓ Decreases"
            print(f"  • {row['Feature']}: {row['Value']:.4f} | SHAP: {row['SHAP_Value']:.4f} {direction} risk")
        
        return {
            'expected_value': expected_value,
            'prediction_value': prediction_value,
            'top_features': explanation_df.head(10).to_dict('records')
        }
    
    def generate_all_plots(self, X, sample_index=0):
        """
        Generate all SHAP visualizations
        
        Args:
            X: Feature matrix
            sample_index: Sample to use for force/waterfall plots
        """
        print("\n" + "="*60)
        print("GENERATING ALL SHAP VISUALIZATIONS")
        print("="*60)
        
        # Calculate SHAP values
        self.calculate_shap_values(X)
        
        # Summary plot
        self.plot_summary(X)
        
        # Bar plot
        self.plot_bar(X, save_path="outputs/shap_bar_plot.png")
        
        # Force plot
        self.plot_force(X, sample_index=sample_index)
        
        # Waterfall plot
        self.plot_waterfall(X, sample_index=sample_index, save_path="outputs/shap_waterfall.png")
        
        # Detailed explanation
        self.explain_prediction(X, sample_index=sample_index)
        
        print("\n" + "="*60)
        print("ALL SHAP VISUALIZATIONS GENERATED")
        print("="*60)


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    
    try:
        # Load preprocessed data
        preprocessor = DataPreprocessor()
        X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
        
        # Engineer features
        engineer = FeatureEngineer()
        X_train_eng, X_test_eng = engineer.engineer_features_pipeline(X_train, X_test, y_train)
        
        # Initialize SHAP explainer
        explainer = SHAPExplainer()
        
        # Generate all visualizations
        explainer.generate_all_plots(X_test_eng, sample_index=0)
        
        print("\n✓ SHAP analysis complete!")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please train the model first.")
