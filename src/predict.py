"""
Prediction Module
Makes predictions on new loan applications
"""

import pandas as pd
import numpy as np
import joblib
import yaml
import os


class LoanPredictor:
    """
    Makes predictions for loan default risk
    """
    
    def __init__(self, config_path='config.yaml', model_path=None):
        """
        Initialize predictor
        
        Args:
            config_path: Path to configuration file
            model_path: Path to trained model file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        if model_path is None:
            model_path = self.config['output']['model_path']
        
        self.model_path = model_path
        self.model = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load trained model from disk"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}. Train the model first!")
        
        print(f"Loading model from {self.model_path}...")
        model_data = joblib.load(self.model_path)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        
        print(f"✓ Model loaded successfully!")
        print(f"Features required: {len(self.feature_names)}")
    
    def prepare_input(self, input_data):
        """
        Prepare input data for prediction
        
        Args:
            input_data: Dictionary or DataFrame with applicant information
            
        Returns:
            DataFrame ready for prediction
        """
        # Convert dict to DataFrame if needed
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = input_data.copy()
        
        # Ensure all required features are present
        missing_features = set(self.feature_names) - set(input_df.columns)
        if missing_features:
            # Add missing features with default values (0)
            for feature in missing_features:
                input_df[feature] = 0
        
        # Select only required features in the correct order
        input_df = input_df[self.feature_names]
        
        return input_df
    
    def predict(self, input_data, return_proba=True):
        """
        Make prediction for loan default
        
        Args:
            input_data: Dictionary or DataFrame with applicant information
            return_proba: Whether to return probability scores
            
        Returns:
            Dictionary with prediction results
        """
        # Prepare input
        input_df = self.prepare_input(input_data)
        
        # Make prediction
        prediction = self.model.predict(input_df)[0]
        probabilities = self.model.predict_proba(input_df)[0]
        default_prob = float(probabilities[1])
        
        # Determine risk level based on probability thresholds
        # More realistic thresholds for loan default risk
        if default_prob >= 0.15:  # 15% or higher = HIGH RISK
            risk_level = 'HIGH RISK'
        elif default_prob >= 0.08:  # 8-15% = MEDIUM RISK
            risk_level = 'MEDIUM RISK'
        else:  # Below 8% = LOW RISK
            risk_level = 'LOW RISK'
        
        result = {
            'prediction': int(prediction),
            'prediction_label': 'Default' if prediction == 1 else 'No Default',
            'risk_level': risk_level,
            'probability_no_default': float(probabilities[0]),
            'probability_default': default_prob,
            'confidence': float(max(probabilities))
        }
        
        # Keep probability data even if not explicitly requested
        # This ensures the dashboard always has probability information
        if not return_proba:
            # If return_proba is False, still include probabilities internally
            # but this branch keeps backward compatibility
            pass
        
        return result
    
    def predict_batch(self, input_data, output_path=None):
        """
        Make predictions for multiple applicants
        
        Args:
            input_data: DataFrame with multiple applicants
            output_path: Path to save predictions (optional)
            
        Returns:
            DataFrame with predictions
        """
        print(f"\n=== Making Batch Predictions ===")
        print(f"Number of applications: {len(input_data)}")
        
        # Prepare input
        input_df = self.prepare_input(input_data)
        
        # Make predictions
        predictions = self.model.predict(input_df)
        probabilities = self.model.predict_proba(input_df)
        
        # Create results DataFrame with probability-based risk levels
        results_df = input_data.copy()
        results_df['Prediction'] = predictions
        results_df['Prediction_Label'] = ['Default' if p == 1 else 'No Default' for p in predictions]
        results_df['Probability_No_Default'] = probabilities[:, 0]
        results_df['Probability_Default'] = probabilities[:, 1]
        
        # Risk level based on probability thresholds
        def get_risk_level(prob):
            if prob >= 0.15:
                return 'HIGH RISK'
            elif prob >= 0.08:
                return 'MEDIUM RISK'
            else:
                return 'LOW RISK'
        
        results_df['Risk_Level'] = [get_risk_level(prob) for prob in probabilities[:, 1]]
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            results_df.to_csv(output_path, index=False)
            print(f"✓ Predictions saved to {output_path}")
        
        # Print summary
        default_count = sum(predictions)
        print(f"\n📊 Prediction Summary:")
        print(f"  • Total applications: {len(predictions)}")
        print(f"  • Predicted defaults: {default_count} ({default_count/len(predictions)*100:.1f}%)")
        print(f"  • Predicted no defaults: {len(predictions) - default_count} ({(len(predictions)-default_count)/len(predictions)*100:.1f}%)")
        
        return results_df
    
    def explain_prediction(self, input_data):
        """
        Provide explanation for a prediction
        
        Args:
            input_data: Dictionary or DataFrame with applicant information
            
        Returns:
            Dictionary with prediction and top contributing features
        """
        # Get prediction
        result = self.predict(input_data, return_proba=True)
        
        # Prepare input
        input_df = self.prepare_input(input_data)
        
        # Get feature values
        feature_values = input_df.iloc[0].to_dict()
        
        # Get feature importances from model
        feature_importances = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': self.model.feature_importances_,
            'Value': [feature_values[f] for f in self.feature_names]
        }).sort_values('Importance', ascending=False)
        
        # Top contributing features
        top_features = feature_importances.head(5).to_dict('records')
        
        result['top_contributing_features'] = top_features
        
        return result
    
    def predict_single_applicant(self, 
                                  income, 
                                  loan_amount, 
                                  credit_score, 
                                  days_past_due,
                                  loan_duration,
                                  late_payment_percentage,
                                  gender=None,
                                  employment_type=None):
        """
        Convenience method to predict for a single applicant with explicit parameters
        
        Args:
            income: Monthly income
            loan_amount: Requested loan amount
            credit_score: Credit score
            days_past_due: Days past due on payments
            loan_duration: Loan duration in months
            late_payment_percentage: Percentage of late payments
            gender: Gender (optional)
            employment_type: Employment type (optional)
            
        Returns:
            Dictionary with prediction results
        """
        applicant_data = {
            'Income': income,
            'LoanAmount': loan_amount,
            'CreditScore': credit_score,
            'DaysPastDue': days_past_due,
            'LoanDuration': loan_duration,
            'LatePaymentPercentage': late_payment_percentage
        }
        
        if gender is not None:
            applicant_data['Gender'] = gender
        if employment_type is not None:
            applicant_data['EmploymentType'] = employment_type
        
        return self.explain_prediction(applicant_data)


if __name__ == "__main__":
    # Example usage
    print("="*60)
    print("LOAN DEFAULT PREDICTION SYSTEM")
    print("="*60)
    
    # Initialize predictor
    try:
        predictor = LoanPredictor()
        
        # Example: Single applicant prediction
        print("\n=== Single Applicant Prediction ===")
        
        applicant = {
            'Gender': 1,  # Encoded
            'Income': 0.5,  # Normalized
            'LoanAmount': 0.7,  # Normalized
            'CreditScore': 0.3,  # Normalized (low)
            'DaysPastDue': 1.2,  # Normalized (high)
            'LoanDuration': 0.6,  # Normalized
            'LatePaymentPercentage': 0.8,  # Normalized (high)
            'EmploymentType': 0  # Encoded
        }
        
        result = predictor.explain_prediction(applicant)
        
        print(f"\n🎯 Prediction: {result['prediction_label']}")
        print(f"📊 Risk Level: {result['risk_level']}")
        print(f"💯 Default Probability: {result['probability_default']:.2%}")
        print(f"🔒 Confidence: {result['confidence']:.2%}")
        
        print("\n🔍 Top Contributing Features:")
        for i, feat in enumerate(result['top_contributing_features'][:5], 1):
            print(f"  {i}. {feat['Feature']}: {feat['Value']:.4f} (Importance: {feat['Importance']:.4f})")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please train the model first by running: python src/train_model.py")
