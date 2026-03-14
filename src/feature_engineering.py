"""
Feature Engineering Module
Creates new features and performs feature selection
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import yaml


class FeatureEngineer:
    """
    Creates and selects features for loan risk prediction
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def create_derived_features(self, df):
        """
        Create new features from existing ones
        
        Args:
            df: DataFrame with original features
            
        Returns:
            DataFrame with additional engineered features
        """
        print("\n=== Creating Derived Features ===")
        
        df_eng = df.copy()
        
        # Debt-to-Income Ratio
        if 'LoanAmount' in df.columns and 'Income' in df.columns:
            df_eng['DebtToIncomeRatio'] = df['LoanAmount'] / (df['Income'] + 1)
            print("✓ Created DebtToIncomeRatio")
        
        # Loan per Month
        if 'LoanAmount' in df.columns and 'LoanDuration' in df.columns:
            df_eng['LoanPerMonth'] = df['LoanAmount'] / (df['LoanDuration'] + 1)
            print("✓ Created LoanPerMonth")
        
        # Payment Risk Score (combines late payments and days past due)
        if 'LatePaymentPercentage' in df.columns and 'DaysPastDue' in df.columns:
            df_eng['PaymentRiskScore'] = (
                df['LatePaymentPercentage'] * 0.6 + 
                (df['DaysPastDue'] / 100) * 0.4
            )
            print("✓ Created PaymentRiskScore")
        
        # Credit Score Category (if not normalized)
        if 'CreditScore' in df.columns:
            # Create bins for credit score
            df_eng['CreditScoreCategory'] = pd.cut(
                df['CreditScore'], 
                bins=[-np.inf, 0.3, 0.6, np.inf],
                labels=[0, 1, 2]  # Low, Medium, High
            ).astype(int)
            print("✓ Created CreditScoreCategory")
        
        # High Risk Flag
        if 'DaysPastDue' in df.columns:
            df_eng['HighRiskFlag'] = (df['DaysPastDue'] > df['DaysPastDue'].quantile(0.75)).astype(int)
            print("✓ Created HighRiskFlag")
        
        # Income Stability (if income is high relative to loan)
        if 'Income' in df.columns and 'LoanAmount' in df.columns:
            df_eng['IncomeStability'] = (df['Income'] / (df['LoanAmount'] + 1))
            print("✓ Created IncomeStability")
        
        print(f"\nOriginal features: {df.shape[1]}")
        print(f"Total features after engineering: {df_eng.shape[1]}")
        print(f"New features created: {df_eng.shape[1] - df.shape[1]}")
        
        return df_eng
    
    def select_best_features(self, X, y, k=15):
        """
        Select top K features using statistical tests
        
        Args:
            X: Feature matrix
            y: Target variable
            k: Number of features to select
            
        Returns:
            X with selected features, list of selected feature names
        """
        print(f"\n=== Selecting Top {k} Features ===")
        
        # Use SelectKBest with f_classif
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        X_selected = selector.fit_transform(X, y)
        
        # Get selected feature names
        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()
        
        # Get feature scores
        scores = selector.scores_
        feature_scores = pd.DataFrame({
            'Feature': X.columns,
            'Score': scores
        }).sort_values('Score', ascending=False)
        
        print("\nTop 10 Features by Score:")
        print(feature_scores.head(10).to_string(index=False))
        
        print(f"\nSelected Features ({len(selected_features)}):")
        for feat in selected_features:
            print(f"  • {feat}")
        
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features
    
    def get_feature_importance(self, X_train, y_train, top_n=10):
        """
        Calculate feature importance using Random Forest
        
        Args:
            X_train: Training features
            y_train: Training labels
            top_n: Number of top features to display
            
        Returns:
            DataFrame with feature importance
        """
        print(f"\n=== Calculating Feature Importance (Top {top_n}) ===")
        
        # Train a quick Random Forest to get feature importance
        rf = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        
        # Get feature importance
        importance_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\nFeature Importance:")
        print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def engineer_features_pipeline(self, X_train, X_test, y_train=None, select_features=False):
        """
        Complete feature engineering pipeline
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels (required if select_features=True)
            select_features: Whether to perform feature selection
            
        Returns:
            X_train_eng, X_test_eng, [selected_features if select_features=True]
        """
        print("="*60)
        print("STARTING FEATURE ENGINEERING PIPELINE")
        print("="*60)
        
        # Create derived features
        X_train_eng = self.create_derived_features(X_train)
        X_test_eng = self.create_derived_features(X_test)
        
        # Feature selection (optional)
        if select_features and y_train is not None:
            X_train_eng, selected_features = self.select_best_features(X_train_eng, y_train, k=15)
            X_test_eng = X_test_eng[selected_features]
            
            print("\n" + "="*60)
            print("FEATURE ENGINEERING COMPLETED WITH SELECTION")
            print("="*60)
            
            return X_train_eng, X_test_eng, selected_features
        
        print("\n" + "="*60)
        print("FEATURE ENGINEERING COMPLETED")
        print("="*60)
        
        return X_train_eng, X_test_eng


if __name__ == "__main__":
    # Example usage
    from data_preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    # Engineer features
    engineer = FeatureEngineer()
    X_train_eng, X_test_eng = engineer.engineer_features_pipeline(
        X_train, X_test, y_train, select_features=False
    )
    
    # Get feature importance
    importance_df = engineer.get_feature_importance(X_train_eng, y_train)
    
    print(f"\n=== Final Dataset ===")
    print(f"X_train_eng shape: {X_train_eng.shape}")
    print(f"X_test_eng shape: {X_test_eng.shape}")
