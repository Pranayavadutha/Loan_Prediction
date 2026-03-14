"""
Visualization Module
Creates charts and plots for loan risk prediction analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, classification_report
)
import plotly.express as px
import plotly.graph_objects as go
import yaml
import os


class Visualizer:
    """
    Creates visualizations for model performance and data analysis
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set style
        sns.set_style(self.config['visualization']['style'])
        plt.rcParams['figure.figsize'] = self.config['visualization']['figure_size']
    
    def plot_feature_importance(self, importance_df, top_n=10, save_path=None):
        """
        Plot feature importance
        
        Args:
            importance_df: DataFrame with 'Feature' and 'Importance' columns
            top_n: Number of top features to display
            save_path: Path to save plot
        """
        print(f"\n=== Creating Feature Importance Plot (Top {top_n}) ===")
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(
            data=top_features,
            y='Feature',
            x='Importance',
            palette='viridis'
        )
        
        plt.title('Top Feature Importance for Loan Default Prediction', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
        plt.ylabel('Features', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.config['output']['feature_importance_path']
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=self.config['visualization']['dpi'], bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {save_path}")
        
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save plot
        """
        print("\n=== Creating Confusion Matrix ===")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['No Default', 'Default'],
            yticklabels=['No Default', 'Default'],
            cbar_kws={'label': 'Count'}
        )
        
        plt.title('Confusion Matrix - Loan Default Prediction', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.config['output']['confusion_matrix_path']
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=self.config['visualization']['dpi'], bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
        
        plt.close()
    
    def plot_roc_curve(self, y_true, y_pred_proba, save_path=None):
        """
        Plot ROC curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save plot
        """
        print("\n=== Creating ROC Curve ===")
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
        plt.title('ROC Curve - Loan Default Prediction', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.config['output']['roc_curve_path']
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=self.config['visualization']['dpi'], bbox_inches='tight')
        print(f"✓ ROC curve saved to {save_path}")
        print(f"  AUC Score: {roc_auc:.4f}")
        
        plt.close()
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, save_path=None):
        """
        Plot Precision-Recall curve
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            save_path: Path to save plot
        """
        print("\n=== Creating Precision-Recall Curve ===")
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall', fontsize=12, fontweight='bold')
        plt.ylabel('Precision', fontsize=12, fontweight='bold')
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold', pad=20)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Precision-Recall curve saved to {save_path}")
        
        plt.close()
    
    def plot_default_distribution(self, y, save_path=None):
        """
        Plot distribution of default vs no default
        
        Args:
            y: Target labels
            save_path: Path to save plot
        """
        print("\n=== Creating Default Distribution Plot ===")
        
        # Count values
        counts = pd.Series(y).value_counts()
        labels = ['No Default', 'Default']
        colors = ['#2ecc71', '#e74c3c']
        
        # Create pie chart
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Pie chart
        axes[0].pie(counts, labels=labels, autopct='%1.1f%%', 
                   colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
        axes[0].set_title('Default Distribution (Pie Chart)', fontsize=14, fontweight='bold', pad=20)
        
        # Bar chart
        sns.barplot(x=labels, y=counts.values, palette=colors, ax=axes[1])
        axes[1].set_title('Default Distribution (Bar Chart)', fontsize=14, fontweight='bold', pad=20)
        axes[1].set_ylabel('Count', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Category', fontsize=12, fontweight='bold')
        
        # Add value labels on bars
        for i, v in enumerate(counts.values):
            axes[1].text(i, v + max(counts)*0.02, str(v), 
                        ha='center', fontweight='bold', fontsize=11)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Default distribution saved to {save_path}")
        
        print(f"  No Default: {counts[0]} ({counts[0]/len(y)*100:.1f}%)")
        print(f"  Default: {counts[1]} ({counts[1]/len(y)*100:.1f}%)")
        
        plt.close()
    
    def plot_correlation_heatmap(self, X, save_path=None):
        """
        Plot correlation heatmap of features
        
        Args:
            X: Feature matrix
            save_path: Path to save plot
        """
        print("\n=== Creating Correlation Heatmap ===")
        
        # Calculate correlation
        if hasattr(X, 'corr'):
            corr = X.corr()
        else:
            corr = pd.DataFrame(X).corr()
        
        plt.figure(figsize=(14, 12))
        sns.heatmap(
            corr, 
            annot=False, 
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8}
        )
        
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Correlation heatmap saved to {save_path}")
        
        plt.close()
    
    def plot_interactive_feature_importance(self, importance_df, top_n=15):
        """
        Create interactive feature importance plot using Plotly
        
        Args:
            importance_df: DataFrame with 'Feature' and 'Importance' columns
            top_n: Number of top features to display
            
        Returns:
            Plotly figure object
        """
        print(f"\n=== Creating Interactive Feature Importance (Top {top_n}) ===")
        
        top_features = importance_df.head(top_n).sort_values('Importance')
        
        fig = go.Figure(go.Bar(
            x=top_features['Importance'],
            y=top_features['Feature'],
            orientation='h',
            marker=dict(
                color=top_features['Importance'],
                colorscale='Viridis',
                showscale=True
            )
        ))
        
        fig.update_layout(
            title='Feature Importance for Loan Default Prediction',
            xaxis_title='Importance Score',
            yaxis_title='Features',
            height=600,
            template='plotly_white'
        )
        
        return fig
    
    def create_performance_dashboard(self, y_true, y_pred, y_pred_proba, 
                                    importance_df, save_dir='outputs'):
        """
        Create complete performance dashboard with all visualizations
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities
            importance_df: Feature importance DataFrame
            save_dir: Directory to save plots
        """
        print("\n" + "="*60)
        print("CREATING PERFORMANCE DASHBOARD")
        print("="*60)
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Feature importance
        self.plot_feature_importance(
            importance_df, 
            save_path=f"{save_dir}/feature_importance.png"
        )
        
        # Confusion matrix
        self.plot_confusion_matrix(
            y_true, y_pred,
            save_path=f"{save_dir}/confusion_matrix.png"
        )
        
        # ROC curve
        self.plot_roc_curve(
            y_true, y_pred_proba,
            save_path=f"{save_dir}/roc_curve.png"
        )
        
        # Precision-Recall curve
        self.plot_precision_recall_curve(
            y_true, y_pred_proba,
            save_path=f"{save_dir}/precision_recall_curve.png"
        )
        
        # Default distribution
        self.plot_default_distribution(
            y_true,
            save_path=f"{save_dir}/default_distribution.png"
        )
        
        print("\n" + "="*60)
        print("PERFORMANCE DASHBOARD CREATED")
        print("="*60)
        print(f"\nAll visualizations saved to: {save_dir}/")


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    from train_model import ModelTrainer
    
    # Load and prepare data
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    # Engineer features
    engineer = FeatureEngineer()
    X_train_eng, X_test_eng = engineer.engineer_features_pipeline(X_train, X_test, y_train)
    
    # Train model
    trainer = ModelTrainer()
    model, metrics = trainer.train_pipeline(X_train_eng, X_test_eng, y_train, y_test)
    
    # Get predictions
    y_pred = model.predict(X_test_eng)
    y_pred_proba = model.predict_proba(X_test_eng)[:, 1]
    
    # Get feature importance
    importance_df = trainer.get_feature_importance()
    
    # Create visualizations
    visualizer = Visualizer()
    visualizer.create_performance_dashboard(
        y_test, y_pred, y_pred_proba, importance_df
    )
    
    print("\n✓ All visualizations created successfully!")
