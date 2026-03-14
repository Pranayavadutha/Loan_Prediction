"""
Generate Sample Loan Dataset
Creates realistic loan application data for training
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_loan_dataset(n_samples=5000, output_path='data/raw/loan_dataset.csv'):
    """
    Generate synthetic loan dataset
    
    Args:
        n_samples: Number of samples to generate
        output_path: Path to save the dataset
    """
    print(f"Generating {n_samples} loan application records...")
    
    # Generate features
    data = {}
    
    # Gender (0: Female, 1: Male)
    data['Gender'] = np.random.choice(['Male', 'Female'], n_samples, p=[0.55, 0.45])
    
    # Employment Type
    employment_types = ['Full-Time', 'Part-Time', 'Self-Employed', 'Unemployed']
    data['EmploymentType'] = np.random.choice(
        employment_types, 
        n_samples, 
        p=[0.6, 0.2, 0.15, 0.05]
    )
    
    # Income (monthly, in dollars)
    # Different distributions based on employment type
    income = []
    for emp in data['EmploymentType']:
        if emp == 'Full-Time':
            income.append(np.random.normal(5500, 2000))
        elif emp == 'Part-Time':
            income.append(np.random.normal(2500, 800))
        elif emp == 'Self-Employed':
            income.append(np.random.gamma(3, 1500))
        else:  # Unemployed
            income.append(np.random.uniform(0, 1000))
    
    data['Income'] = np.clip(income, 500, 20000)
    
    # Loan Amount Requested
    # Correlated with income
    loan_amount = data['Income'] * np.random.uniform(2, 8, n_samples)
    data['LoanAmount'] = np.clip(loan_amount, 5000, 200000)
    
    # Loan Duration (months)
    data['LoanDuration'] = np.random.choice(
        [12, 24, 36, 48, 60, 72, 84, 96, 120, 180, 240, 360],
        n_samples,
        p=[0.05, 0.1, 0.15, 0.15, 0.2, 0.15, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01]
    )
    
    # Credit Score (300-850)
    credit_score_base = np.random.beta(5, 2, n_samples) * 550 + 300
    # Adjust based on employment
    for i, emp in enumerate(data['EmploymentType']):
        if emp == 'Unemployed':
            credit_score_base[i] -= np.random.uniform(50, 150)
        elif emp == 'Full-Time':
            credit_score_base[i] += np.random.uniform(0, 50)
    
    data['CreditScore'] = np.clip(credit_score_base, 300, 850)
    
    # Days Past Due
    # Higher for lower credit scores
    days_past_due = []
    for score in data['CreditScore']:
        if score > 700:
            days_past_due.append(np.random.exponential(2))
        elif score > 600:
            days_past_due.append(np.random.exponential(8))
        else:
            days_past_due.append(np.random.exponential(20))
    
    data['DaysPastDue'] = np.clip(days_past_due, 0, 180)
    
    # Late Payment Percentage
    # Correlated with days past due and credit score
    late_payment_pct = []
    for score, days in zip(data['CreditScore'], data['DaysPastDue']):
        base_pct = (850 - score) / 550 * 50  # Inverse relation with credit score
        days_factor = days / 180 * 30  # Direct relation with days past due
        pct = base_pct + days_factor + np.random.normal(0, 5)
        late_payment_pct.append(pct)
    
    data['LatePaymentPercentage'] = np.clip(late_payment_pct, 0, 100)
    
    # Calculate default probability (target variable)
    # Based on multiple risk factors
    default_probability = []
    
    for i in range(n_samples):
        # Risk factors
        debt_to_income = data['LoanAmount'][i] / (data['Income'][i] * 12)
        credit_risk = (850 - data['CreditScore'][i]) / 550
        payment_risk = data['LatePaymentPercentage'][i] / 100
        delay_risk = data['DaysPastDue'][i] / 180
        employment_risk = {'Full-Time': 0.1, 'Part-Time': 0.3, 
                          'Self-Employed': 0.4, 'Unemployed': 0.8}[data['EmploymentType'][i]]
        
        # Combine risk factors
        risk_score = (
            debt_to_income * 0.3 +
            credit_risk * 0.25 +
            payment_risk * 0.2 +
            delay_risk * 0.15 +
            employment_risk * 0.1
        )
        
        # Add some randomness
        risk_score += np.random.normal(0, 0.1)
        
        default_probability.append(np.clip(risk_score, 0, 1))
    
    # Convert probability to binary default (0: No Default, 1: Default)
    data['Default'] = (np.array(default_probability) > 0.5).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Round numeric columns
    df['Income'] = df['Income'].round(2)
    df['LoanAmount'] = df['LoanAmount'].round(2)
    df['CreditScore'] = df['CreditScore'].round(0).astype(int)
    df['DaysPastDue'] = df['DaysPastDue'].round(0).astype(int)
    df['LatePaymentPercentage'] = df['LatePaymentPercentage'].round(2)
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # Print statistics
    print(f"\n✓ Dataset generated successfully!")
    print(f"  Saved to: {output_path}")
    print(f"\n📊 Dataset Statistics:")
    print(f"  Total records: {len(df)}")
    print(f"  Features: {len(df.columns) - 1}")
    print(f"  Target: Default")
    print(f"\n📈 Class Distribution:")
    print(f"  No Default (0): {(df['Default'] == 0).sum()} ({(df['Default'] == 0).sum()/len(df)*100:.1f}%)")
    print(f"  Default (1): {(df['Default'] == 1).sum()} ({(df['Default'] == 1).sum()/len(df)*100:.1f}%)")
    
    print(f"\n📋 Feature Summary:")
    print(df.describe())
    
    print(f"\n📝 Sample Records:")
    print(df.head(10))
    
    return df


if __name__ == "__main__":
    # Generate dataset
    df = generate_loan_dataset(n_samples=5000, output_path='data/raw/loan_dataset.csv')
    
    print("\n" + "="*60)
    print("DATASET GENERATION COMPLETE")
    print("="*60)
    print("\nYou can now proceed with:")
    print("1. python src/data_preprocessing.py")
    print("2. python src/train_model.py")
    print("3. streamlit run app/streamlit_app.py")
