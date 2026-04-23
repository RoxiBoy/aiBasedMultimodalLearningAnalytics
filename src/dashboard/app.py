"""
Phase 4b: Streamlit Dashboard
Interactive Web Dashboard for Learning Analytics

Run with: streamlit run src/dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from src.dashboard.prediction_utils import (
    build_encoder_maps,
    build_preset_inputs,
    build_prototype_features,
    get_demo_reference,
    get_feature_columns,
    make_feature_frame,
)

st.set_page_config(
    page_title="AI-Driven Learning Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = "/Users/bhawanisiwakoti/Documents/projects/multimodal_learning_analyitcs/data/processed"
MODELS_DIR = "/Users/bhawanisiwakoti/Documents/projects/multimodal_learning_analyitcs/models"
RAW_DATA_DIR = "/Users/bhawanisiwakoti/Documents/projects/multimodal_learning_analyitcs/data/raw"

# ============================================================================
# LOAD DATA AND MODELS
# ============================================================================

@st.cache_data
def load_data():
    df = pd.read_csv(f"{DATA_DIR}/processed_data.csv")
    df_raw = pd.read_csv(f"{RAW_DATA_DIR}/studentInfo.csv")
    feature_importance = pd.read_csv(f"{MODELS_DIR}/feature_importance.csv")
    return df, df_raw, feature_importance

@st.cache_resource
def load_models():
    rf_model = joblib.load(f"{MODELS_DIR}/at_risk_rf_model.joblib")
    gb_model = joblib.load(f"{MODELS_DIR}/at_risk_gb_model.joblib")
    scaler = joblib.load(f"{MODELS_DIR}/feature_scaler.joblib")
    return rf_model, gb_model, scaler

df, df_raw, feature_importance = load_data()
rf_model, gb_model, scaler = load_models()

FEATURE_COLS = get_feature_columns(df)
ENCODER_MAPS = build_encoder_maps(df_raw)
REGION_OPTIONS = ENCODER_MAPS['region']['classes']
EDUCATION_OPTIONS = ENCODER_MAPS['highest_education']['classes']
IMD_OPTIONS = ENCODER_MAPS['imd_band']['classes']
AGE_OPTIONS = ENCODER_MAPS['age_band']['classes']
DEMO_REFERENCE = get_demo_reference(df)

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.title("Learning Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "Overview",
    "Student Search",
    "Prototype Demo",
    "Engagement Analysis",
    "Performance Analysis",
    "Model Insights"
])

st.sidebar.markdown("---")
st.sidebar.header("Filters")

modules = ["All"] + sorted(df['code_module'].unique().tolist())
selected_module = st.sidebar.selectbox("Select Module", modules)

risk_options = ["All", "At-Risk", "Not At-Risk"]
selected_risk = st.sidebar.selectbox("At-Risk Status", risk_options)

df_filtered = df.copy()
if selected_module != "All":
    df_filtered = df_filtered[df_filtered['code_module'] == selected_module]
if selected_risk == "At-Risk":
    df_filtered = df_filtered[df_filtered['at_risk'] == 1]
elif selected_risk == "Not At-Risk":
    df_filtered = df_filtered[df_filtered['at_risk'] == 0]

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================

if page == "Overview":
    st.title("AI-Driven Multimodal Learning Analytics")
    st.markdown("### Personalized Education Dashboard")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    total_students = len(df_filtered)
    at_risk_count = df_filtered['at_risk'].sum()
    at_risk_pct = at_risk_count / total_students * 100 if total_students > 0 else 0
    avg_engagement = df_filtered['session_count'].mean()
    avg_score = df_filtered['weighted_avg_score'].mean()
    
    col1.metric("Total Students", f"{total_students:,}")
    col2.metric("At-Risk Students", f"{at_risk_count:,}", f"{at_risk_pct:.1f}%")
    col3.metric("Avg Sessions", f"{avg_engagement:.1f}")
    col4.metric("Avg Score", f"{avg_score:.1f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Final Results Distribution")
        result_counts = df_filtered['final_result'].value_counts()
        st.bar_chart(result_counts)
    
    with col2:
        st.subheader("At-Risk by Module")
        module_risk = df_filtered.groupby('code_module')['at_risk'].mean() * 100
        st.bar_chart(module_risk)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Session Count Distribution")
        fig, ax = plt.subplots()
        ax.hist(df_filtered['session_count'], bins=30, color='#3498db', edgecolor='white')
        ax.set_xlabel('Sessions')
        ax.set_ylabel('Frequency')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Average Score Distribution")
        fig, ax = plt.subplots()
        ax.hist(df_filtered['avg_score'], bins=30, color='#2ecc71', edgecolor='white')
        ax.set_xlabel('Score')
        ax.set_ylabel('Frequency')
        st.pyplot(fig)
    
    st.info("""
    Model Performance:
    - At-Risk Prediction F1-Score: 0.94
    - ROC-AUC: 0.98
    
    Top Predictive Features:
    1. Activity Span (25.7%)
    2. Submission Timing (16.2%)
    3. Weighted Score (10.1%)
    """)

# ============================================================================
# PAGE: STUDENT SEARCH
# ============================================================================

elif page == "Student Search":
    st.title("Student Search and Prediction")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        student_id = st.number_input("Enter Student ID", min_value=0, step=1)
    
    with col2:
        search_btn = st.button("Search", type="primary")
    
    if search_btn and student_id:
        student_data = df[df['id_student'] == student_id]
        
        if len(student_data) > 0:
            st.success(f"Found {len(student_data)} record(s) for Student ID: {student_id}")
            
            for idx, row in student_data.iterrows():
                st.markdown("### Student Record")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown("**Demographics**")
                    st.write(f"Module: {row['code_module']}")
                    st.write(f"Presentation: {row['code_presentation']}")
                    st.write(f"Previous Attempts: {row['num_of_prev_attempts']}")
                
                with col2:
                    st.markdown("**Engagement**")
                    st.write(f"Sessions: {row['session_count']}")
                    st.write(f"Total Clicks: {row['total_clicks']}")
                    st.write(f"Activity Span: {row['activity_span']} days")
                
                with col3:
                    st.markdown("**Performance**")
                    st.write(f"Avg Score: {row['avg_score']:.1f}")
                    st.write(f"Weighted Score: {row['weighted_avg_score']:.1f}")
                    st.write(f"Assessments: {row['num_assessments']}")
                
                with col4:
                    st.markdown("**Prediction**")
                    at_risk = "AT-RISK" if row['at_risk'] == 1 else "OK"
                    st.write(f"Status: {at_risk}")
                    st.write(f"Final Result: {row['final_result']}")
                
                st.markdown("---")
                
                st.subheader("AI Prediction")
                
                X_student = row[FEATURE_COLS].to_frame().T
                
                rf_proba = rf_model.predict_proba(X_student)[0]
                gb_proba = gb_model.predict_proba(X_student)[0]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Random Forest Prediction:**")
                    st.write(f"  Not At-Risk: {rf_proba[0]*100:.1f}%")
                    st.write(f"  At-Risk: {rf_proba[1]*100:.1f}%")
                
                with col2:
                    st.write("**Gradient Boosting Prediction:**")
                    st.write(f"  Not At-Risk: {gb_proba[0]*100:.1f}%")
                    st.write(f"  At-Risk: {gb_proba[1]*100:.1f}%")
                
        else:
            st.warning(f"No student found with ID: {student_id}")
    
    st.markdown("---")
    st.subheader(f"Filtered Students ({len(df_filtered):,})")
    
    if len(df_filtered) > 0:
        st.dataframe(
            df_filtered[['id_student', 'code_module', 'session_count', 'total_clicks', 
                       'avg_score', 'at_risk', 'final_result']].head(50),
            use_container_width=True
        )

# ============================================================================
# PAGE: PROTOTYPE DEMO
# ============================================================================

elif page == "Prototype Demo":
    st.title("Adaptive Learning Prototype")
    st.markdown("### Experience the AI-Driven Personalized Learning System")
    st.markdown("---")
    
    # Preset Profile Selection
    st.markdown("### Quick Presets")
    preset_options = ["Custom", "High-Risk Student", "Successful Student"]
    selected_preset = st.selectbox("Select Profile", preset_options, index=0)
    
    preset_inputs = build_preset_inputs(DEMO_REFERENCE, selected_preset)
    preset_gender = preset_inputs["gender"]
    preset_age = preset_inputs["age_band"]
    preset_education = preset_inputs["education"]
    preset_region = preset_inputs["region"]
    preset_imd = preset_inputs["imd_band"]
    preset_disability = preset_inputs["disability"]
    preset_prev_attempts = preset_inputs["num_prev_attempts"]
    preset_credits = preset_inputs["studied_credits"]
    preset_module = preset_inputs["module"]
    preset_sessions = preset_inputs["session_count"]
    preset_clicks = preset_inputs["total_clicks"]
    preset_resources = preset_inputs["unique_resources"]
    preset_span = preset_inputs["activity_span"]
    preset_activity_day = preset_inputs["activity_immediacy"]
    preset_num_assess = preset_inputs["num_assessments"]
    preset_avg_score = preset_inputs["avg_score"]
    preset_weighted_score = preset_inputs["weighted_avg_score"]
    preset_improvement = preset_inputs["score_improvement"]
    
    st.markdown("---")
    st.info("Enter student data below to get AI predictions and personalized recommendations!")
    
    st.markdown("### Enter Student Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Demographics")
        gender = st.selectbox("Gender", ["M", "F"], index=0 if preset_gender == "M" else 1)
        age_band = st.selectbox("Age Band", AGE_OPTIONS, index=AGE_OPTIONS.index(preset_age) if preset_age in AGE_OPTIONS else 0)
        education = st.selectbox("Highest Education", EDUCATION_OPTIONS, index=EDUCATION_OPTIONS.index(preset_education) if preset_education in EDUCATION_OPTIONS else 0)
        region = st.selectbox("Region", REGION_OPTIONS, index=REGION_OPTIONS.index(preset_region) if preset_region in REGION_OPTIONS else 0)
        imd_band = st.selectbox("Index of Multiple Deprivation", IMD_OPTIONS, index=IMD_OPTIONS.index(preset_imd) if preset_imd in IMD_OPTIONS else 0)
        disability = st.selectbox("Disability", ["N", "Y"], index=0 if preset_disability == "N" else 1)
        num_prev_attempts = st.number_input("Previous Attempts", min_value=0, max_value=6, value=preset_prev_attempts)
        studied_credits = st.number_input("Studied Credits", min_value=30, max_value=655, value=preset_credits, step=30)
    
    with col2:
        st.markdown("#### Engagement and Performance")
        module = st.selectbox("Module", ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"], index={"AAA": 0, "BBB": 1, "CCC": 2, "DDD": 3, "EEE": 4, "FFF": 5, "GGG": 6}[preset_module])
        session_count = st.slider("VLE Sessions (days active)", 0, 300, preset_sessions)
        total_clicks = st.slider("Total Clicks", 0, 5000, preset_clicks)
        unique_resources = st.slider("Unique Resources Accessed", 0, 500, preset_resources)
        activity_span = st.slider("Activity Span (days)", 0, 300, preset_span)
        activity_immediacy = st.slider("First Activity Day", -30, 300, preset_activity_day)
        
        st.markdown("#### Assessment Scores")
        num_assessments = st.slider("Number of Assessments", 0, 10, preset_num_assess)
        avg_score = st.slider("Average Score", 0, 100, preset_avg_score)
        weighted_avg_score = st.slider("Weighted Score (%)", 0, 100, preset_weighted_score)
        score_improvement = st.slider("Score Improvement", 0, 100, preset_improvement)
    
    st.markdown("---")
    
    predict_btn = st.button("Get AI Prediction and Recommendations", type="primary")

    if predict_btn:
        feature_dict = build_prototype_features({
            "num_prev_attempts": num_prev_attempts,
            "studied_credits": studied_credits,
            "gender": gender,
            "region": region,
            "education": education,
            "imd_band": imd_band,
            "age_band": age_band,
            "disability": disability,
            "session_count": session_count,
            "total_clicks": total_clicks,
            "unique_resources": unique_resources,
            "activity_span": activity_span,
            "activity_immediacy": activity_immediacy,
            "num_assessments": num_assessments,
            "avg_score": avg_score,
            "weighted_avg_score": weighted_avg_score,
            "score_improvement": score_improvement
        }, ENCODER_MAPS)

        X_new = make_feature_frame(feature_dict, FEATURE_COLS)

        rf_proba = rf_model.predict_proba(X_new)[0]
        gb_proba = gb_model.predict_proba(X_new)[0]
        
        at_risk_prob = gb_proba[1]
        is_at_risk = at_risk_prob > 0.5
        
        st.markdown("---")
        
        st.markdown("### AI Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        if is_at_risk:
            col1.error("AT-RISK")
            col2.metric("Risk Probability", f"{at_risk_prob*100:.1f}%")
        else:
            col1.success("NOT AT-RISK")
            col2.metric("Success Probability", f"{(1-at_risk_prob)*100:.1f}%")
        
        col3.metric("Confidence", f"{max(rf_proba[1], gb_proba[1])*100:.1f}%")
        
        # Debug: Show derived values
        with st.expander("Debug: Show Derived Feature Values"):
            st.write("These values are sent to the model:")
            st.json(feature_dict)
        
        st.markdown("---")
        
        st.markdown("### Personalized Recommendations")
        
        recommendations = []
        
        if session_count < 20:
            recommendations.append("Increase VLE engagement - aim for at least 5 sessions per week")
        if activity_span < 50:
            recommendations.append("Start earlier - your activity span is low")
        if avg_score < 70:
            recommendations.append("Improve scores - review module materials")
        if unique_resources < 30:
            recommendations.append("Explore more resources for better understanding")
        if activity_immediacy > 30:
            recommendations.append("Don't delay - start first activity within the first week")
        
        if not is_at_risk:
            recommendations.append("Great job - keep up your current patterns!")
        
        if recommendations:
            for rec in recommendations:
                st.write(f"- {rec}")
        else:
            st.write("- Great job - your patterns indicate success!")
        
        if is_at_risk:
            st.markdown("---")
            
            st.markdown("### Adaptive Learning Plan")
            
            st.warning("Based on your profile, we recommend:")
            
            # Dynamic recommendations based on student data
            early_plan = []
            mid_plan = []
            late_plan = []
            
            # Week 1-2 recommendations (immediate actions)
            if session_count < 10:
                early_plan.append("Log in to VLE at least 3 times this week")
                early_plan.append("Complete orientation module within 3 days")
            elif session_count < 20:
                early_plan.append("Aim for 4-5 VLE sessions per week")
                early_plan.append("Access introduction materials")
            
            if activity_immediacy > 14:
                early_plan.append("Start first activity today")
            
            if unique_resources < 10:
                early_plan.append("Browse at least 3 different resource types")
            
            if not early_plan:
                early_plan.append("Continue current engagement pattern")
            
            # Week 3-4 recommendations (mid-term actions)
            if num_assessments < 2:
                mid_plan.append("Complete at least 2 assessments")
            
            if avg_score < 60:
                mid_plan.append("Review core module materials")
                mid_plan.append("Seek help on difficult topics")
            elif avg_score < 75:
                mid_plan.append("Review feedback from assessments")
                mid_plan.append("Practice additional exercises")
            
            if unique_resources < 20:
                mid_plan.append("Explore advanced resources")
            
            if not mid_plan:
                mid_plan.append("Prepare for final assessments")
            
            # Week 5+ recommendations (ongoing)
            if avg_score < 70:
                late_plan.append("Focus on weak areas identified in feedback")
                late_plan.append("Attend revision sessions if available")
            else:
                late_plan.append("Review all topics thoroughly")
            
            late_plan.append("Submit assignments at least 3 days before deadline")
            late_plan.append("Practice with past exam questions")
            
            # Display dynamic plans
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("**Week 1-2: Immediate Actions**")
                for item in early_plan:
                    st.write(f"- {item}")
            
            with col2:
                st.markdown("**Week 3-4: Build Momentum**")
                for item in mid_plan:
                    st.write(f"- {item}")
            
            with col3:
                st.markdown("**Week 5+: Maintain & Review**")
                for item in late_plan:
                    st.write(f"- {item}")
        
        st.markdown("---")
        st.markdown("### Model Confidence Info")
        st.info(f"""
        Prediction Details:
        - Random Forest confidence: {max(rf_proba)*100:.1f}%
        - Gradient Boosting confidence: {max(gb_proba)*100:.1f}%
        
        Key factors in this prediction:
        - Activity span ({activity_span} days)
        - Session count ({session_count})
        - Average score ({avg_score})
        
        Based on the OULAD dataset of {len(df):,} student records.
        """)

# ============================================================================
# PAGE: ENGAGEMENT ANALYSIS
# ============================================================================

elif page == "Engagement Analysis":
    st.title("Engagement Analysis")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    avg_sessions = df_filtered['session_count'].mean()
    avg_clicks = df_filtered['total_clicks'].mean()
    avg_span = df_filtered['activity_span'].mean()
    low_eng = (df_filtered['engagement_risk'] == 1).sum()
    
    col1.metric("Avg Sessions", f"{avg_sessions:.1f}")
    col2.metric("Avg Clicks", f"{avg_clicks:.1f}")
    col3.metric("Avg Activity Span", f"{avg_span:.1f} days")
    col4.metric("Low Engagement", f"{low_eng:,}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sessions by Result")
        session_by_result = df_filtered.groupby('final_result')['session_count'].mean().sort_values(ascending=False)
        st.bar_chart(session_by_result)
    
    with col2:
        st.subheader("Clicks by Result")
        clicks_by_result = df_filtered.groupby('final_result')['total_clicks'].mean().sort_values(ascending=False)
        st.bar_chart(clicks_by_result)
    
    st.markdown("---")
    
    st.subheader("Engagement vs At-Risk")
    st.scatter_chart(
        df_filtered[['session_count', 'total_clicks', 'at_risk']].head(1000),
        x='session_count',
        y='total_clicks',
        color='at_risk'
    )

# ============================================================================
# PAGE: PERFORMANCE ANALYSIS
# ============================================================================

elif page == "Performance Analysis":
    st.title("Performance Analysis")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    
    avg_score = df_filtered['weighted_avg_score'].mean()
    avg_max = df_filtered['max_score'].mean()
    avg_improve = df_filtered['score_improvement'].mean()
    distinction = (df_filtered['final_result'] == 'Distinction').sum()
    
    col1.metric("Avg Weighted Score", f"{avg_score:.1f}")
    col2.metric("Avg Max Score", f"{avg_max:.1f}")
    col3.metric("Avg Score Improvement", f"{avg_improve:.1f}")
    col4.metric("Distinctions", f"{distinction:,}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Average Score by Result")
        score_by_result = df_filtered.groupby('final_result')['avg_score'].mean().sort_values(ascending=False)
        st.bar_chart(score_by_result)
    
    with col2:
        st.subheader("Weighted Score by Result")
        weighted_by_result = df_filtered.groupby('final_result')['weighted_avg_score'].mean().sort_values(ascending=False)
        st.bar_chart(weighted_by_result)
    
    st.markdown("---")
    
    st.subheader("Score vs Engagement")
    st.scatter_chart(
        df_filtered[['avg_score', 'session_count', 'at_risk']].head(1000),
        x='avg_score',
        y='session_count',
        color='at_risk'
    )

# ============================================================================
# PAGE: MODEL INSIGHTS
# ============================================================================

elif page == "Model Insights":
    st.title("Model Insights")
    st.markdown("---")
    
    st.subheader("Model Performance")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Random Forest F1", "0.937")
    col2.metric("Gradient Boosting F1", "0.944")
    col3.metric("ROC-AUC", "0.984")
    
    st.markdown("---")
    
    st.subheader("Top 10 Feature Importance")
    
    top_10 = feature_importance.head(10)
    
    importance_data = pd.DataFrame({
        'Feature': top_10['feature'],
        'Importance': top_10['importance']
    }).set_index('Feature')
    
    st.bar_chart(importance_data['Importance'])
    
    st.markdown("---")
    
    st.subheader("Key Insights")
    
    st.info("""
    Top Predictive Features:
    1. Activity Span (25.7%) - How long student stays engaged
    2. Submission Timing (16.2%) - When assignments are submitted
    3. Weighted Score (10.1%) - Overall assessment performance
    
    Model Interpretation:
    - Activity pattern is most predictive of success
    - Early engagement = better outcomes
    - Consistent submissions = higher pass rates
    """)
    
    st.subheader("Recommendations")
    st.warning("""
    1. Monitor activity span - Students with short activity spans need early intervention
    2. Track submission timing - Later submissions correlate with lower scores
    3. Encourage engagement - Higher session counts = better results
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown(
    "*AI-Driven Multimodal Learning Analytics - Built with Python, scikit-learn, Streamlit*"
)
