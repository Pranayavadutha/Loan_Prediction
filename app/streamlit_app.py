"""
Streamlit Dashboard for Loan Risk Prediction
Interactive web application for making loan default predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import plotly.graph_objects as go
import plotly.express as px
import shap
import matplotlib.pyplot as plt

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import LoanPredictor
from src.shap_explainer import SHAPExplainer
from src.business_rules import BusinessRulesEngine
import joblib


# Page configuration
st.set_page_config(
    page_title="Loan Risk Prediction System",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 48px;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 20px;
    }
    .sub-header {
        font-size: 24px;
        font-weight: bold;
        color: #2ca02c;
        padding: 10px 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .high-risk {
        color: #e74c3c;
        font-weight: bold;
        font-size: 32px;
    }
    .medium-risk {
        color: #f39c12;
        font-weight: bold;
        font-size: 32px;
    }
    .low-risk {
        color: #2ecc71;
        font-weight: bold;
        font-size: 32px;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and SHAP explainer"""
    try:
        predictor = LoanPredictor()
        
        # Create SHAP explainer for the model
        explainer = shap.TreeExplainer(predictor.model)
        
        return predictor, explainer
    except FileNotFoundError:
        return None, None


def create_gauge_chart(probability, title):
    """Create a gauge chart for probability visualization"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24}},
        delta={'reference': 15},  # Reference line at 15% (HIGH RISK threshold)
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 8], 'color': '#2ecc71'},      # LOW RISK: 0-8%
                {'range': [8, 15], 'color': '#f39c12'},     # MEDIUM RISK: 8-15%
                {'range': [15, 100], 'color': '#e74c3c'}    # HIGH RISK: 15%+
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 15  # Threshold at 15% for HIGH RISK
            }
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def main():
    """Main application"""
    
    # Header
    st.markdown('<p class="main-header">💰 Loan Risk Prediction System</p>', unsafe_allow_html=True)
    st.markdown("### Powered by Machine Learning & Explainable AI")
    st.markdown("---")
    
    # Load model and SHAP explainer
    predictor, shap_explainer = load_model()
    
    if predictor is None:
        st.error("⚠️ Model not found! Please train the model first by running: `python src/train_model.py`")
        st.stop()
    
    # Sidebar - Input form
    st.sidebar.header("📋 Loan Application Details")
    st.sidebar.markdown("Enter the applicant's information below:")
    
    # Input fields
    with st.sidebar.form("prediction_form"):
        st.subheader("Personal Information")
        
        gender = st.selectbox(
            "Gender",
            options=["Male", "Female"],
            help="Applicant's gender"
        )
        
        employment_type = st.selectbox(
            "Employment Type",
            options=["Full-Time", "Part-Time", "Self-Employed", "Unemployed"],
            help="Type of employment"
        )
        
        st.subheader("Financial Information")
        
        income = st.number_input(
            "Monthly Income ($)",
            min_value=0,
            max_value=50000,
            value=5000,
            step=100,
            help="Monthly income in dollars"
        )
        
        loan_amount = st.number_input(
            "Loan Amount Requested ($)",
            min_value=0,
            max_value=500000,
            value=50000,
            step=1000,
            help="Requested loan amount"
        )
        
        loan_duration = st.slider(
            "Loan Duration (months)",
            min_value=6,
            max_value=360,
            value=60,
            step=6,
            help="Loan duration in months"
        )
        
        st.subheader("Credit Information")
        
        credit_score = st.slider(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=650,
            step=10,
            help="Credit score (300-850)"
        )
        
        days_past_due = st.number_input(
            "Days Past Due",
            min_value=0,
            max_value=365,
            value=0,
            step=1,
            help="Number of days past due on previous payments"
        )
        
        late_payment_percentage = st.slider(
            "Late Payment Percentage (%)",
            min_value=0.0,
            max_value=100.0,
            value=10.0,
            step=1.0,
            help="Percentage of late payments"
        )
        
        submit_button = st.form_submit_button("🔍 Predict Default Risk", use_container_width=True)
    
    # Main content area
    if submit_button:
        # Prepare input data with RAW values first (for feature engineering)
        raw_data = {
            'Gender': 1 if gender == "Male" else 0,
            'EmploymentType': {"Full-Time": 0, "Part-Time": 1, "Self-Employed": 2, "Unemployed": 3}[employment_type],
            'Income': income,
            'LoanAmount': loan_amount,
            'CreditScore': credit_score,
            'DaysPastDue': days_past_due,
            'LoanDuration': loan_duration,
            'LatePaymentPercentage': late_payment_percentage,
        }
        
        # Create engineered features (same logic as feature_engineering.py)
        debt_to_income = loan_amount / max(income, 1)  # Avoid division by zero
        loan_per_month = loan_amount / max(loan_duration, 1)
        payment_risk_score = (late_payment_percentage / 100) * 0.7 + (days_past_due / 365) * 0.3
        income_stability = income / max(loan_amount, 1)
        
        # Credit score category (0=Poor, 1=Fair, 2=Good, 3=Excellent)
        if credit_score < 580:
            credit_score_category = 0
        elif credit_score < 670:
            credit_score_category = 1
        elif credit_score < 740:
            credit_score_category = 2
        else:
            credit_score_category = 3
        
        # High risk flag
        high_risk_flag = 1 if (credit_score < 600 or days_past_due > 30 or late_payment_percentage > 20) else 0
        
        # Now normalize all values for the model
        applicant_data = {
            'Gender': raw_data['Gender'],
            'EmploymentType': raw_data['EmploymentType'],
            'Income': (income - 2000) / 3000,
            'LoanAmount': (loan_amount - 10000) / 30000,
            'CreditScore': (credit_score - 500) / 200,
            'DaysPastDue': (days_past_due - 5) / 30,
            'LoanDuration': (loan_duration - 30) / 50,
            'LatePaymentPercentage': (late_payment_percentage - 10) / 20,
            'DebtToIncomeRatio': (debt_to_income - 3) / 5,
            'LoanPerMonth': (loan_per_month - 500) / 1000,
            'PaymentRiskScore': payment_risk_score,  # Already 0-1 scale
            'CreditScoreCategory': credit_score_category,
            'HighRiskFlag': high_risk_flag,
            'IncomeStability': income_stability
        }
        
        # Make prediction
        with st.spinner("Analyzing loan application..."):
            result = predictor.explain_prediction(applicant_data)
        
        # Apply Business Rules Layer
        business_rules = BusinessRulesEngine()
        business_evaluation = business_rules.evaluate_application(raw_data, result['probability_default'])
        
        # Two-Layer Decision Architecture Display
        st.markdown("## 🏦 Two-Layer Decision Analysis")
        st.markdown("**Banking-Grade Risk Assessment: Machine Learning + Business Rules**")
        st.markdown("---")
        
        # Layer 1: ML Model Prediction
        st.markdown("### 🤖 Layer 1: Machine Learning Prediction")
        col1, col2, col3 = st.columns([2, 2, 2])
        
        with col1:
            st.markdown("**ML Risk Assessment**")
            if result['risk_level'] == 'HIGH RISK':
                st.markdown(f'<p class="high-risk">⚠️ {result["risk_level"]}</p>', unsafe_allow_html=True)
            elif result['risk_level'] == 'MEDIUM RISK':
                st.markdown(f'<p class="medium-risk">⚡ {result["risk_level"]}</p>', unsafe_allow_html=True)
            else:
                st.markdown(f'<p class="low-risk">✅ {result["risk_level"]}</p>', unsafe_allow_html=True)
            
            st.caption(f"Based on {result['probability_default']:.1%} default probability")
            st.caption("🟢 LOW: <8% | 🟡 MEDIUM: 8-15% | 🔴 HIGH: ≥15%")
        
        with col2:
            st.markdown("**Default Probability**")
            st.metric(
                "ML Model Output",
                f"{result['probability_default']:.1%}",
                delta=None
            )
            st.metric(
                "Model Confidence",
                f"{result['confidence']:.1%}",
                delta=None
            )
        
        with col3:
            st.markdown("**Risk Gauge**")
            gauge_fig = create_gauge_chart(
                result['probability_default'],
                "ML Risk Score"
            )
            st.plotly_chart(gauge_fig, use_container_width=True)
        
        st.markdown("---")
        
        # Layer 2: Business Rules Evaluation
        st.markdown("### 📋 Layer 2: Business Rule Validation")
        
        col1, col2, col3 = st.columns([2, 2, 2])
        
        with col1:
            st.markdown("**Business Risk Score**")
            st.metric(
                "Rule-Based Score",
                f"{business_evaluation['business_risk_score']:.1f}/100",
                delta=None
            )
            if business_evaluation['hard_reject']:
                st.error("❌ **HARD REJECT TRIGGERED**")
            elif business_evaluation['manual_review_required']:
                st.warning("⚠️ **MANUAL REVIEW REQUIRED**")
            else:
                st.success("✅ **RULES PASSED**")
        
        with col2:
            st.markdown("**Hybrid Score**")
            st.metric(
                "Combined Assessment",
                f"{business_evaluation['final_hybrid_score']:.1f}/100",
                delta=None
            )
            st.caption("60% ML + 40% Business Rules")
        
        with col3:
            st.markdown("**Final Classification**")
            final_risk = business_evaluation['final_risk_level']
            if final_risk == 'HIGH RISK':
                st.markdown(f'<p class="high-risk">⚠️ {final_risk}</p>', unsafe_allow_html=True)
            elif final_risk == 'MEDIUM RISK':
                st.markdown(f'<p class="medium-risk">⚡ {final_risk}</p>', unsafe_allow_html=True)
            else:
                st.markdown(f'<p class="low-risk">✅ {final_risk}</p>', unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Final Decision
        st.markdown("### ✅ Final Lending Decision")
        
        if business_evaluation['hard_reject']:
            st.error(f"""
            **❌ APPLICATION REJECTED**
            
            This application has been **automatically rejected** due to critical risk factors 
            that exceed acceptable lending thresholds.
            
            **Decision Basis:** Business Rule Hard Reject Override
            """)
            final_recommendation = "REJECT APPLICATION"
            recommendation_color = "red"
        elif business_evaluation['manual_review_required']:
            st.warning(f"""
            **⚠️ MANUAL REVIEW REQUIRED**
            
            This application requires **human underwriter review** due to marginal risk factors.
            Automated systems cannot make a definitive decision.
            
            **Decision Basis:** Business Rule Flag + ML Assessment
            """)
            final_recommendation = "SEND TO UNDERWRITER"
            recommendation_color = "orange"
        elif business_evaluation['final_risk_level'] == 'HIGH RISK':
            st.error(f"""
            **❌ HIGH RISK - REJECT OR REQUIRE COLLATERAL**
            
            The combined ML + Business Rule assessment indicates **high default risk**.
            
            **Decision Basis:** Hybrid Scoring Model
            """)
            final_recommendation = "REJECT / High Collateral"
            recommendation_color = "red"
        elif business_evaluation['final_risk_level'] == 'MEDIUM RISK':
            st.warning(f"""
            **⚡ MEDIUM RISK - CONDITIONAL APPROVAL**
            
            The application shows moderate risk with some concerns.
            
            **Decision Basis:** Hybrid Scoring Model
            """)
            final_recommendation = "Conditional Approval"
            recommendation_color = "orange"
        else:
            st.success(f"""
            **✅ LOW RISK - APPROVE**
            
            The application meets all lending criteria with minimal default risk.
            
            **Decision Basis:** Hybrid Scoring Model
            """)
            final_recommendation = "APPROVE LOAN"
            recommendation_color = "green"
        
        st.markdown(f"**Final Recommendation:** **{final_recommendation}**")
        
        # Reason Codes
        st.markdown("---")
        st.markdown("### 📝 Decision Reason Codes")
        
        if business_evaluation['reason_codes']:
            st.markdown("**Factors Identified:**")
            for i, reason in enumerate(business_evaluation['reason_codes'], 1):
                if 'REJECT' in reason or 'below' in reason.lower() or 'elevated' in reason.lower():
                    st.error(f"{i}. {reason}")
                elif 'REVIEW' in reason or 'marginal' in reason.lower():
                    st.warning(f"{i}. {reason}")
                else:
                    st.info(f"{i}. {reason}")
            
            # Detailed explanation
            with st.expander("📖 View Detailed Explanations"):
                detailed_explanation = business_rules.get_detailed_explanation(business_evaluation)
                st.markdown(detailed_explanation)
        else:
            st.success("✅ **No adverse factors identified** - All business rules satisfied")
        
        st.markdown("---")
        
        st.markdown("---")
        
        # Feature importance
        st.markdown("### 🔍 Top Contributing Factors")
        
        top_features = result['top_contributing_features'][:5]
        
        # Create DataFrame for display
        feature_df = pd.DataFrame([
            {
                'Feature': f['Feature'],
                'Value': f['Value'],
                'Importance': f['Importance'],
                'Impact': '↑ Increases Risk' if f['Value'] * f['Importance'] > 0 else '↓ Decreases Risk'
            }
            for f in top_features
        ])
        
        # Display table
        st.dataframe(
            feature_df,
            use_container_width=True,
            hide_index=True
        )
        
        # Visualization of feature contributions
        st.markdown("### 📊 Feature Contribution Visualization")
        
        # Add color explanation
        st.markdown("""
        **Color Legend:**
        - 🟢 **Green**: Negative values - Feature decreases default risk (Good for approval)
        - 🟡 **Yellow**: Near-zero values - Neutral impact on risk
        - 🔴 **Red**: Positive values - Feature increases default risk (Bad for approval)
        """)
        
        feature_names = [f['Feature'] for f in top_features]
        feature_values = [f['Value'] for f in top_features]
        
        fig = px.bar(
            x=feature_values,
            y=feature_names,
            orientation='h',
            labels={'x': 'Normalized Value', 'y': 'Feature'},
            title='Top 5 Feature Values (Normalized)',
            color=feature_values,
            color_continuous_scale='RdYlGn_r'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.caption("💡 Higher positive values (red) indicate features that increase the likelihood of loan default.")
        
        # SHAP Waterfall Plot - Dynamic Explanation
        st.markdown("---")
        st.markdown("### 🔍 SHAP Waterfall Plot - Why This Prediction?")
        st.markdown("""
        This plot shows **exactly how each feature contributes** to the final prediction:
        - **Base value**: Average model prediction (4.4% default rate)
        - **Red bars**: Features **increasing** default risk
        - **Blue bars**: Features **decreasing** default risk
        - **Final value**: Actual prediction for this applicant
        """)
        
        # Generate SHAP values for current input
        with st.spinner("Generating SHAP explanation..."):
            # Prepare input using predictor's method to ensure exact same preprocessing
            input_df = predictor.prepare_input(applicant_data)
            
            # Verify model prediction matches (for debugging SHAP alignment)
            model_proba = predictor.model.predict_proba(input_df)[0, 1]
            
            # Calculate SHAP values
            shap_values = shap_explainer.shap_values(input_df)
            
            # Get base value
            base_value = shap_explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[1] if len(base_value) > 1 else base_value[0]
            
            # Get SHAP values for positive class (default)
            if len(shap_values.shape) == 3:
                # Binary classification: [samples, features, classes]
                shap_values_sample = shap_values[0, :, 1]
            else:
                # Single class
                shap_values_sample = shap_values[0]
            
            # Calculate what SHAP predicts (should match model_proba)
            shap_prediction = float(base_value + np.sum(shap_values_sample))
            
            # Create SHAP Explanation object
            shap_explanation = shap.Explanation(
                values=shap_values_sample,
                base_values=base_value,
                data=input_df.values[0],
                feature_names=predictor.feature_names  # Use model's feature names to ensure order
            )
            
            # Generate waterfall plot
            plt.figure(figsize=(10, 8))
            shap.waterfall_plot(shap_explanation, show=False)
            fig_shap = plt.gcf()  # Get the current figure created by SHAP
            st.pyplot(fig_shap, use_container_width=True, clear_figure=True)
            
            # Explanation text with VERIFIED prediction from SHAP
            st.info(f"""
            **How to Read This Plot:**
            - Starting from the base value ({base_value:.3f} or {base_value*100:.1f}%)
            - Each feature either pushes the prediction **UP** (red) or **DOWN** (blue)
            - All contributions sum to the final prediction: **{shap_prediction:.1%}**
            - Model prediction: **{model_proba:.1%}** (should match SHAP sum)
            
            **Key Insight:** This shows the **actual mathematical contribution** of each feature to your prediction, 
            not just importance scores. This is the most accurate explanation of why the model made this decision.
            """)
        
        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommendations")
        
        default_prob = result['probability_default']
        
        if default_prob >= 0.15:  # HIGH RISK
            st.error(f"""
            **⚠️ HIGH RISK - Loan Default Likely (Default Probability: {default_prob:.1%})**
            
            Recommendations:
            - ❌ **REJECT** or require substantial additional collateral
            - Request a creditworthy co-signer
            - Reduce loan amount significantly (50%+ reduction recommended)
            - Extend loan duration to lower monthly payments
            - Require improvement in credit score before reapplying
            - Consider debt consolidation first
            """)
        elif default_prob >= 0.08:  # MEDIUM RISK
            st.warning(f"""
            **⚡ MEDIUM RISK - Conditional Approval (Default Probability: {default_prob:.1%})**
            
            Recommendations:
            - ⚠️ **APPROVE WITH CONDITIONS**
            - Require additional collateral or co-signer
            - Implement stricter payment terms
            - Consider reducing loan amount by 20-30%
            - Monitor payment history closely
            - Offer financial counseling resources
            """)
        else:  # LOW RISK
            st.success(f"""
            **✅ LOW RISK - Loan Approval Recommended (Default Probability: {default_prob:.1%})**
            
            Applicant shows good indicators:
            - ✓ Stable financial profile
            - ✓ Good credit history
            - ✓ Low default probability
            - ✓ Standard loan terms applicable
            - Proceed with normal approval process
            """)
    
    else:
        # Welcome screen
        st.markdown("### 👋 Welcome to the Loan Risk Prediction System")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.info("""
            **📝 Step 1: Enter Details**
            
            Fill in the applicant's information in the sidebar.
            """)
        
        with col2:
            st.info("""
            **🔍 Step 2: Analyze**
            
            Click the 'Predict Default Risk' button to get results.
            """)
        
        with col3:
            st.info("""
            **📊 Step 3: Review**
            
            Review the prediction and contributing factors.
            """)
        
        st.markdown("---")
        
        # Risk Classification Rules
        st.markdown("### 📋 Risk Classification Rules")
        st.info("""
        **How We Classify Default Risk:**
        
        Our model predicts the **probability of loan default** (0-100%), which is then classified into risk levels:
        
        | Default Probability | Risk Level | Decision |
        |-------------------|------------|----------|
        | **0% - 8%** | 🟢 LOW RISK | Approve with standard terms |
        | **8% - 15%** | 🟡 MEDIUM RISK | Conditional approval required |
        | **15% - 100%** | 🔴 HIGH RISK | Reject or require high collateral |
        
        **Why these thresholds?**
        - The average default rate in our dataset is 4.4%
        - Industry standards: Most banks reject loans with >10-15% default probability
        - Risk multiplier: 15% is 3.4x the baseline risk (4.4%), justifying HIGH RISK classification
        
        **Example:** If probability = 20%, Risk Level = HIGH RISK (20% > 15% threshold)
        """)
        
        st.markdown("---")
        
        # Display model info
        st.markdown("### 🤖 Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Model Type:** Random Forest Classifier
            
            **Features Used:**
            - Personal Information (Gender, Employment)
            - Financial Metrics (Income, Loan Amount)
            - Credit History (Score, Payment Behavior)
            - Loan Details (Duration)
            """)
        
        with col2:
            st.markdown("""
            **Explainability:**
            - SHAP (SHapley Additive exPlanations)
            - Feature Importance Analysis
            - Individual Prediction Explanations
            
            **Accuracy:** High-performance ML model
            """)


if __name__ == "__main__":
    main()
