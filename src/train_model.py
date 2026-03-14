"""
Model Training Module
Trains Random Forest model and evaluates performance
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
from sklearn.model_selection import cross_val_score
import joblib
import yaml
import os
import matplotlib.pyplot as plt
import seaborn as sns


class ModelTrainer:
    """
    Trains and evaluates Random Forest model for loan default prediction
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.feature_names = None
    
    def build_model(self):
        """Build Random Forest Classifier with config parameters"""
        print("\n=== Building Random Forest Model ===")
        
        model_params = self.config['model']
        
        self.model = RandomForestClassifier(
            n_estimators=model_params['n_estimators'],
            max_depth=model_params['max_depth'],
            min_samples_split=model_params['min_samples_split'],
            min_samples_leaf=model_params['min_samples_leaf'],
            random_state=model_params['random_state'],
            n_jobs=model_params['n_jobs']
        )
        
        print(f"Model: {model_params['name']}")
        print(f"Parameters:")
        print(f"  • n_estimators: {model_params['n_estimators']}")
        print(f"  • max_depth: {model_params['max_depth']}")
        print(f"  • min_samples_split: {model_params['min_samples_split']}")
        print(f"  • min_samples_leaf: {model_params['min_samples_leaf']}")
        print(f"  • random_state: {model_params['random_state']}")
        
        return self.model
    
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        print("\n=== Training Model ===")
        
        if self.model is None:
            self.build_model()
        
        # Store feature names
        if hasattr(X_train, 'columns'):
            self.feature_names = X_train.columns.tolist()
        
        # Train model
        print("Training in progress...")
        self.model.fit(X_train, y_train)
        print("✓ Training completed!")
        
        return self.model
    
    def evaluate(self, X_test, y_test, X_train=None, y_train=None):
        """
        Evaluate model performance
        
        Args:
            X_test: Test features
            y_test: Test labels
            X_train: Training features (optional, for training set evaluation)
            y_train: Training labels (optional, for training set evaluation)
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("\n=== Evaluating Model ===")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Print results
        print("\n📊 Test Set Performance:")
        print(f"  • Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  • Precision: {metrics['precision']:.4f}")
        print(f"  • Recall:    {metrics['recall']:.4f}")
        print(f"  • F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  • ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        # Training set evaluation (optional)
        if X_train is not None and y_train is not None:
            y_train_pred = self.model.predict(X_train)
            train_accuracy = accuracy_score(y_train, y_train_pred)
            print(f"\n📊 Training Set Accuracy: {train_accuracy:.4f}")
            
            # Check for overfitting
            if train_accuracy - metrics['accuracy'] > 0.1:
                print("⚠️  Warning: Possible overfitting detected!")
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\n📋 Confusion Matrix:")
        print(f"  True Negatives:  {cm[0][0]}")
        print(f"  False Positives: {cm[0][1]}")
        print(f"  False Negatives: {cm[1][0]}")
        print(f"  True Positives:  {cm[1][1]}")
        
        # Classification Report
        print("\n📄 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))
        
        # Store metrics
        self.metrics = metrics
        self.confusion_matrix = cm
        
        return metrics
    
    def cross_validate(self, X, y, cv=None):
        """
        Perform cross-validation
        
        Args:
            X: Features
            y: Labels
            cv: Number of folds (default from config)
            
        Returns:
            Cross-validation scores
        """
        print("\n=== Performing Cross-Validation ===")
        
        if cv is None:
            cv = self.config['training']['cv_folds']
        
        scores = cross_val_score(
            self.model, X, y, 
            cv=cv, 
            scoring='accuracy',
            n_jobs=-1
        )
        
        print(f"Cross-Validation Scores ({cv} folds):")
        for i, score in enumerate(scores, 1):
            print(f"  Fold {i}: {score:.4f}")
        
        print(f"\nMean CV Score: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def get_feature_importance(self, top_n=10):
        """
        Get feature importance from trained model
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print(f"\n=== Top {top_n} Important Features ===")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def save_model(self, filepath=None):
        """
        Save trained model to disk
        
        Args:
            filepath: Path to save model (default from config)
        """
        if filepath is None:
            filepath = self.config['output']['model_path']
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model and feature names
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'metrics': getattr(self, 'metrics', None)
        }
        
        joblib.dump(model_data, filepath)
        print(f"\n✓ Model saved to {filepath}")
    
    def load_model(self, filepath=None):
        """
        Load trained model from disk
        
        Args:
            filepath: Path to load model from (default from config)
        """
        if filepath is None:
            filepath = self.config['output']['model_path']
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.metrics = model_data.get('metrics', None)
        
        print(f"✓ Model loaded from {filepath}")
        return self.model
    
    def train_pipeline(self, X_train, X_test, y_train, y_test, save=True):
        """
        Complete training pipeline
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
            save: Whether to save the model
            
        Returns:
            Trained model, evaluation metrics
        """
        print("="*60)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*60)
        
        # Build and train model
        self.build_model()
        self.train(X_train, y_train)
        
        # Evaluate model
        metrics = self.evaluate(X_test, y_test, X_train, y_train)
        
        # Cross-validation
        self.cross_validate(X_train, y_train)
        
        # Feature importance
        importance_df = self.get_feature_importance()
        
        # Save model
        if save:
            self.save_model()
        
        print("\n" + "="*60)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
        print("="*60)
        
        return self.model, metrics


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    # Engineer features
    engineer = FeatureEngineer()
    X_train_eng, X_test_eng = engineer.engineer_features_pipeline(X_train, X_test, y_train)
    
    # Train model
    trainer = ModelTrainer()
    model, metrics = trainer.train_pipeline(X_train_eng, X_test_eng, y_train, y_test)
    
    print("\n✓ Model training complete!")
    print(f"Final Test Accuracy: {metrics['accuracy']:.4f}")
