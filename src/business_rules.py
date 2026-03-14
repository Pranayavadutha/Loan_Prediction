"""
Business Rules Engine for Loan Risk Assessment
Implements banking industry rules to validate and override ML predictions
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class BusinessRulesEngine:
    """
    Business rules engine that applies banking industry standards
    to validate ML predictions and enforce credit policy
    """
    
    def __init__(self):
        self.hard_reject_reasons = []
        self.manual_review_reasons = []
        self.approval_adjustment_reasons = []
        self.warning_flags = []
    
    def evaluate_application(self, raw_input: Dict, ml_probability: float) -> Dict:
        """
        Evaluate loan application against business rules
        
        Args:
            raw_input: Dictionary with raw (non-normalized) feature values
            ml_probability: ML model's default probability prediction
            
        Returns:
            Dictionary with business rule evaluation results
        """
        # Reset reason lists
        self.hard_reject_reasons = []
        self.manual_review_reasons = []
        self.approval_adjustment_reasons = []
        self.warning_flags = []
        
        # Extract values (handle both raw and normalized inputs)
        credit_score = raw_input.get('CreditScore', raw_input.get('credit_score', 700))
        income = raw_input.get('Income', raw_input.get('income', 3000))
        loan_amount = raw_input.get('LoanAmount', raw_input.get('loan_amount', 10000))
        late_payment_pct = raw_input.get('LatePaymentPercentage', raw_input.get('late_payment_percentage', 0))
        days_past_due = raw_input.get('DaysPastDue', raw_input.get('days_past_due', 0))
        employment_type = raw_input.get('EmploymentType', raw_input.get('employment_type', 0))
        
        # Calculate derived metrics
        debt_to_income = loan_amount / max(income, 1)
        income_to_loan = income / max(loan_amount, 1)
        
        # 1. HARD REJECT RULES
        hard_reject = self._check_hard_reject_rules(
            credit_score, income, loan_amount, late_payment_pct, 
            days_past_due, debt_to_income
        )
        
        # 2. MANUAL REVIEW RULES
        manual_review = self._check_manual_review_rules(
            credit_score, late_payment_pct, debt_to_income, employment_type
        )
        
        # 3. APPROVAL ADJUSTMENT RULES
        adjustment = self._check_approval_adjustment_rules(
            credit_score, income_to_loan, late_payment_pct, days_past_due
        )
        
        # 4. CALCULATE BUSINESS RISK SCORE (0-100)
        business_risk_score = self._calculate_business_risk_score(
            credit_score, income, loan_amount, late_payment_pct,
            days_past_due, debt_to_income
        )
        
        # 5. CALCULATE FINAL HYBRID SCORE
        # Combine ML probability (60%) with Business Risk Score (40%)
        ml_score = ml_probability * 100  # Convert to 0-100 scale
        final_score = (0.6 * ml_score) + (0.4 * business_risk_score)
        
        # 6. DETERMINE FINAL RISK CLASSIFICATION
        final_risk_level = self._determine_final_risk_level(
            final_score, hard_reject, manual_review, adjustment
        )
        
        # 7. GENERATE RECOMMENDATION
        recommendation = self._generate_recommendation(
            final_risk_level, hard_reject, manual_review
        )
        
        # 8. COMPILE ALL REASON CODES
        all_reasons = self._compile_reason_codes()
        
        return {
            'ml_probability': ml_probability,
            'ml_risk_score': ml_score,
            'business_risk_score': business_risk_score,
            'final_hybrid_score': final_score,
            'final_risk_level': final_risk_level,
            'recommendation': recommendation,
            'hard_reject': hard_reject,
            'manual_review_required': manual_review,
            'approval_adjustment': adjustment,
            'reason_codes': all_reasons,
            'hard_reject_reasons': self.hard_reject_reasons,
            'manual_review_reasons': self.manual_review_reasons,
            'approval_adjustment_reasons': self.approval_adjustment_reasons,
            'warning_flags': self.warning_flags
        }
    
    def _check_hard_reject_rules(self, credit_score, income, loan_amount, 
                                   late_payment_pct, days_past_due, debt_to_income) -> bool:
        """Check hard reject conditions"""
        hard_reject = False
        
        if credit_score < 450:
            self.hard_reject_reasons.append("Credit score below minimum threshold (450)")
            hard_reject = True
        
        if late_payment_pct > 40:
            self.hard_reject_reasons.append(f"Late payment percentage too high ({late_payment_pct:.1f}% > 40%)")
            hard_reject = True
        
        if days_past_due > 60:
            self.hard_reject_reasons.append(f"Days past due exceeds limit ({days_past_due} days > 60 days)")
            hard_reject = True
        
        if income <= 300:
            self.hard_reject_reasons.append(f"Monthly income too low (${income:.0f} ≤ $300)")
            hard_reject = True
        
        if debt_to_income > 15:
            self.hard_reject_reasons.append(f"Debt-to-income ratio excessive ({debt_to_income:.1f}x > 15x)")
            hard_reject = True
        
        return hard_reject
    
    def _check_manual_review_rules(self, credit_score, late_payment_pct, 
                                     debt_to_income, employment_type) -> bool:
        """Check manual review conditions"""
        manual_review = False
        
        if 450 <= credit_score < 550:
            self.manual_review_reasons.append(f"Credit score in marginal range ({credit_score}, 450-550)")
            manual_review = True
        
        if 20 <= late_payment_pct <= 40:
            self.manual_review_reasons.append(f"Late payments in caution zone ({late_payment_pct:.1f}%, 20-40%)")
            manual_review = True
        
        if debt_to_income > 8:
            self.manual_review_reasons.append(f"High debt-to-income ratio ({debt_to_income:.1f}x > 8x)")
            manual_review = True
        
        # Employment type mapping: 0=Full-Time, 1=Part-Time, 2=Self-Employed, 3=Unemployed
        if employment_type in [1, 3]:
            employment_names = {1: "Part-Time", 3: "Unemployed"}
            self.manual_review_reasons.append(f"Unstable employment ({employment_names.get(employment_type, 'Unknown')})")
            manual_review = True
        
        return manual_review
    
    def _check_approval_adjustment_rules(self, credit_score, income_to_loan,
                                          late_payment_pct, days_past_due) -> bool:
        """Check if LOW risk should be adjusted to MEDIUM"""
        adjustment = False
        
        if credit_score < 600:
            self.approval_adjustment_reasons.append(f"Below-average credit score ({credit_score} < 600)")
            adjustment = True
        
        if income_to_loan < 0.15:  # Income < 15% of loan amount
            self.approval_adjustment_reasons.append("Low income stability relative to loan size")
            adjustment = True
        
        if late_payment_pct > 10:
            self.approval_adjustment_reasons.append(f"Payment history shows delays ({late_payment_pct:.1f}%)")
            adjustment = True
        
        if days_past_due > 0:
            self.approval_adjustment_reasons.append(f"Currently delinquent ({days_past_due} days past due)")
            adjustment = True
        
        return adjustment
    
    def _calculate_business_risk_score(self, credit_score, income, loan_amount,
                                         late_payment_pct, days_past_due, debt_to_income) -> float:
        """
        Calculate business risk score (0-100)
        Higher score = Higher risk
        """
        score = 0
        
        # Credit Score Component (0-30 points)
        if credit_score < 450:
            score += 30
        elif credit_score < 550:
            score += 25
        elif credit_score < 600:
            score += 20
        elif credit_score < 650:
            score += 15
        elif credit_score < 700:
            score += 10
        elif credit_score < 750:
            score += 5
        # else: 0 points (excellent credit)
        
        # Late Payment Component (0-25 points)
        if late_payment_pct > 40:
            score += 25
        elif late_payment_pct > 30:
            score += 20
        elif late_payment_pct > 20:
            score += 15
        elif late_payment_pct > 10:
            score += 10
        elif late_payment_pct > 5:
            score += 5
        
        # Days Past Due Component (0-20 points)
        if days_past_due > 60:
            score += 20
        elif days_past_due > 30:
            score += 15
        elif days_past_due > 15:
            score += 10
        elif days_past_due > 0:
            score += 5
        
        # Debt-to-Income Component (0-20 points)
        if debt_to_income > 15:
            score += 20
        elif debt_to_income > 10:
            score += 15
        elif debt_to_income > 8:
            score += 12
        elif debt_to_income > 5:
            score += 8
        elif debt_to_income > 3:
            score += 4
        
        # Income Level Component (0-5 points)
        if income < 500:
            score += 5
        elif income < 1000:
            score += 3
        elif income < 2000:
            score += 1
        
        return min(score, 100)  # Cap at 100
    
    def _determine_final_risk_level(self, final_score, hard_reject, 
                                      manual_review, adjustment) -> str:
        """Determine final risk classification"""
        # Hard reject overrides everything
        if hard_reject:
            return "HIGH RISK"
        
        # Use hybrid score for classification
        if final_score >= 20:
            return "HIGH RISK"
        elif final_score >= 10:
            return "MEDIUM RISK"
        else:
            # Even if score is low, adjust if rules flagged issues
            if adjustment:
                return "MEDIUM RISK"
            return "LOW RISK"
    
    def _generate_recommendation(self, final_risk_level, hard_reject, manual_review) -> str:
        """Generate final lending recommendation"""
        if hard_reject:
            return "REJECT"
        elif manual_review:
            return "MANUAL REVIEW REQUIRED"
        elif final_risk_level == "HIGH RISK":
            return "REJECT / High Collateral Required"
        elif final_risk_level == "MEDIUM RISK":
            return "Conditional Approval"
        else:
            return "Approve"
    
    def _compile_reason_codes(self) -> List[str]:
        """Compile all reason codes in priority order"""
        all_reasons = []
        
        # Hard reject reasons have highest priority
        if self.hard_reject_reasons:
            all_reasons.extend(self.hard_reject_reasons)
        
        # Manual review reasons
        if self.manual_review_reasons:
            all_reasons.extend(self.manual_review_reasons)
        
        # Adjustment reasons
        if self.approval_adjustment_reasons:
            all_reasons.extend(self.approval_adjustment_reasons)
        
        return all_reasons if all_reasons else ["No adverse factors identified"]
    
    def get_detailed_explanation(self, results: Dict) -> str:
        """Generate human-readable explanation"""
        explanation = []
        
        explanation.append(f"**Decision: {results['recommendation']}**\n")
        
        if results['hard_reject']:
            explanation.append("**❌ HARD REJECT CRITERIA MET:**")
            for reason in results['hard_reject_reasons']:
                explanation.append(f"  • {reason}")
            explanation.append("")
        
        if results['manual_review_required']:
            explanation.append("**⚠️ MANUAL REVIEW FLAGS:**")
            for reason in results['manual_review_reasons']:
                explanation.append(f"  • {reason}")
            explanation.append("")
        
        if results['approval_adjustment']:
            explanation.append("**📋 RISK ADJUSTMENT FACTORS:**")
            for reason in results['approval_adjustment_reasons']:
                explanation.append(f"  • {reason}")
            explanation.append("")
        
        explanation.append(f"**📊 Risk Scoring:**")
        explanation.append(f"  • ML Model Probability: {results['ml_probability']*100:.1f}%")
        explanation.append(f"  • Business Risk Score: {results['business_risk_score']:.1f}/100")
        explanation.append(f"  • Final Hybrid Score: {results['final_hybrid_score']:.1f}/100")
        explanation.append(f"  • Risk Classification: {results['final_risk_level']}")
        
        return "\n".join(explanation)


if __name__ == "__main__":
    # Test the business rules engine
    engine = BusinessRulesEngine()
    
    # Test case 1: Credit score 300 (should hard reject)
    test_input = {
        'CreditScore': 300,
        'Income': 500,
        'LoanAmount': 4000,
        'LatePaymentPercentage': 23,
        'DaysPastDue': 10,
        'EmploymentType': 1  # Part-time
    }
    
    results = engine.evaluate_application(test_input, ml_probability=0.032)
    print("Test Case 1: Credit Score 300")
    print(engine.get_detailed_explanation(results))
    print("\n" + "="*60 + "\n")
    
    # Test case 2: Good applicant
    test_input2 = {
        'CreditScore': 750,
        'Income': 5000,
        'LoanAmount': 50000,
        'LatePaymentPercentage': 5,
        'DaysPastDue': 0,
        'EmploymentType': 0  # Full-time
    }
    
    results2 = engine.evaluate_application(test_input2, ml_probability=0.024)
    print("Test Case 2: Good Applicant")
    print(engine.get_detailed_explanation(results2))
