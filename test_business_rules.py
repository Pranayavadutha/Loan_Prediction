"""
Test Business Rules Engine with Various Scenarios
"""
from src.business_rules import BusinessRulesEngine

def test_scenario(name, data, ml_probability):
    """Test a specific scenario and display results"""
    print(f"\n{'='*80}")
    print(f"SCENARIO: {name}")
    print(f"{'='*80}")
    print(f"\nInput Data:")
    for key, value in data.items():
        print(f"  {key}: {value}")
    print(f"\nML Model Prediction: {ml_probability:.1%} default probability")
    
    # Evaluate with business rules
    engine = BusinessRulesEngine()
    result = engine.evaluate_application(data, ml_probability)
    
    print(f"\n{'─'*80}")
    print(f"BUSINESS RULES EVALUATION:")
    print(f"{'─'*80}")
    print(f"Hard Reject: {'YES ❌' if result['hard_reject'] else 'NO'}")
    print(f"Manual Review: {'YES ⚠️' if result['manual_review_required'] else 'NO'}")
    print(f"Business Risk Score: {result['business_risk_score']:.1f}/100")
    print(f"Hybrid Score: {result['final_hybrid_score']:.1f}/100")
    
    print(f"Final Risk Level: {result['final_risk_level']}")
    print(f"Recommendation: {result['recommendation']}")
    
    print(f"\nReason Codes ({len(result['reason_codes'])}):")
    if result['reason_codes']:
        for i, reason in enumerate(result['reason_codes'], 1):
            print(f"  {i}. {reason}")
    else:
        print("  ✅ No adverse factors identified")
    
    # Get detailed explanation
    print(f"\n{'─'*80}")
    print("DETAILED EXPLANATION:")
    print(f"{'─'*80}")
    explanation = engine.get_detailed_explanation(result)
    print(explanation)
    
    return result

# Test Case 1: Extreme Bad Credit (User's example)
print("\n" + "="*80)
print("BUSINESS RULES ENGINE - TEST SUITE")
print("="*80)

test_scenario(
    "Extreme Bad Credit - Credit Score 300",
    {
        'CreditScore': 300,
        'Income': 500,
        'LoanAmount': 4000,
        'LatePaymentPercentage': 23.0,
        'DaysPastDue': 10,
        'EmploymentType': 1,  # Part-Time
        'Gender': 0,
        'LoanDuration': 24
    },
    ml_probability=0.032  # ML predicted only 3.2% (unrealistic)
)

# Test Case 2: Marginal Credit - Should Trigger Manual Review
test_scenario(
    "Marginal Credit - Should Trigger Manual Review",
    {
        'CreditScore': 500,
        'Income': 2000,
        'LoanAmount': 15000,
        'LatePaymentPercentage': 15.0,
        'DaysPastDue': 20,
        'EmploymentType': 2,  # Self-Employed
        'Gender': 1,
        'LoanDuration': 36
    },
    ml_probability=0.12  # ML predicted 12% (MEDIUM RISK)
)

# Test Case 3: Good Credit - Should Pass All Rules
test_scenario(
    "Excellent Profile - Should Approve",
    {
        'CreditScore': 750,
        'Income': 5000,
        'LoanAmount': 20000,
        'LatePaymentPercentage': 2.0,
        'DaysPastDue': 0,
        'EmploymentType': 0,  # Full-Time
        'Gender': 1,
        'LoanDuration': 48
    },
    ml_probability=0.03  # ML predicted 3% (LOW RISK)
)

# Test Case 4: High DTI - Should Reject
test_scenario(
    "High Debt-to-Income Ratio",
    {
        'CreditScore': 650,
        'Income': 2000,
        'LoanAmount': 35000,  # DTI = 17.5 (exceeds 15 threshold)
        'LatePaymentPercentage': 8.0,
        'DaysPastDue': 5,
        'EmploymentType': 0,
        'Gender': 1,
        'LoanDuration': 60
    },
    ml_probability=0.08  # ML predicted 8% (MEDIUM RISK)
)

# Test Case 5: Late Payment Over 40% - Should Hard Reject
test_scenario(
    "Excessive Late Payments",
    {
        'CreditScore': 600,
        'Income': 3000,
        'LoanAmount': 10000,
        'LatePaymentPercentage': 45.0,
        'DaysPastDue': 30,
        'EmploymentType': 0,
        'Gender': 0,
        'LoanDuration': 36
    },
    ml_probability=0.18  # ML predicted 18% (HIGH RISK)
)

print("\n" + "="*80)
print("TEST SUITE COMPLETED")
print("="*80)
