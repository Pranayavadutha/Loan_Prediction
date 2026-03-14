"""
Data Preprocessing Module
Handles missing values, encoding, normalization, and train-test split
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import yaml
import os


class DataPreprocessor:
    """
    Preprocesses raw loan data for machine learning
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, filepath=None):
        """Load raw dataset"""
        if filepath is None:
            filepath = self.config['data']['raw_data']
        
        print(f"Loading data from {filepath}...")
        self.df = pd.read_csv(filepath)
        print(f"Data loaded successfully: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def handle_missing_values(self, strategy='drop'):
        """
        Handle missing values
        
        Args:
            strategy: 'drop', 'mean', 'median', 'mode'
        """
        print("\n=== Handling Missing Values ===")
        missing_before = self.df.isnull().sum().sum()
        print(f"Missing values before: {missing_before}")
        
        if strategy == 'drop':
            self.df = self.df.dropna()
        elif strategy == 'mean':
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].mean())
        elif strategy == 'median':
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].median())
        elif strategy == 'mode':
            for col in self.df.columns:
                self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
        
        missing_after = self.df.isnull().sum().sum()
        print(f"Missing values after: {missing_after}")
        print(f"Rows after cleaning: {self.df.shape[0]}")
        
        return self.df
    
    def encode_categorical_variables(self):
        """Encode categorical variables using Label Encoding"""
        print("\n=== Encoding Categorical Variables ===")
        
        categorical_features = self.config['features']['categorical']
        
        for col in categorical_features:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le
                print(f"Encoded {col}: {list(le.classes_)}")
        
        return self.df
    
    def normalize_numeric_features(self, exclude_target=True):
        """
        Normalize numeric features using StandardScaler
        
        Args:
            exclude_target: Whether to exclude target variable from normalization
        """
        print("\n=== Normalizing Numeric Features ===")
        
        numeric_features = self.config['features']['numeric']
        target_col = self.config['features']['target']
        
        # Filter features that exist in dataframe
        features_to_normalize = [f for f in numeric_features if f in self.df.columns]
        
        if exclude_target and target_col in features_to_normalize:
            features_to_normalize.remove(target_col)
        
        print(f"Normalizing features: {features_to_normalize}")
        
        self.df[features_to_normalize] = self.scaler.fit_transform(self.df[features_to_normalize])
        
        return self.df
    
    def train_test_split_data(self, test_size=None, random_state=None):
        """
        Split data into training and testing sets
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n=== Splitting Data ===")
        
        if test_size is None:
            test_size = self.config['training']['test_size']
        if random_state is None:
            random_state = self.config['training']['random_state']
        
        target_col = self.config['features']['target']
        
        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Testing set: {X_test.shape[0]} samples")
        print(f"Features: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, filepath=None):
        """Save cleaned data"""
        if filepath is None:
            filepath = self.config['data']['processed_data']
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.df.to_csv(filepath, index=False)
        print(f"\nProcessed data saved to {filepath}")
    
    def preprocess_pipeline(self, filepath=None, save=True):
        """
        Complete preprocessing pipeline
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("="*60)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*60)
        
        # Load data
        self.load_data(filepath)
        
        # Handle missing values
        self.handle_missing_values(strategy='drop')
        
        # Encode categorical variables
        self.encode_categorical_variables()
        
        # Normalize numeric features
        self.normalize_numeric_features()
        
        # Save processed data
        if save:
            self.save_processed_data()
        
        # Train-test split
        X_train, X_test, y_train, y_test = self.train_test_split_data()
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETED SUCCESSFULLY")
        print("="*60)
        
        return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    print("\n=== Data Summary ===")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train distribution:\n{y_train.value_counts()}")
    print(f"y_test distribution:\n{y_test.value_counts()}")
