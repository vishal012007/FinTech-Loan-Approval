import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

# ==========================================
# 1. Page Configuration & Custom CSS (Dark Theme)
# ==========================================
st.set_page_config(page_title="ProLoan Predictor", layout="wide", page_icon="🚀")

st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    .main-title { font-size: 45px; font-weight: 800; color: #00FF7F; text-align: center; text-shadow: 2px 2px 10px rgba(0, 255, 127, 0.4); margin-bottom: 5px; }
    .sub-title { font-size: 20px; color: #A0AEC0; text-align: center; margin-bottom: 30px; }
    .stButton>button { background: linear-gradient(90deg, #00FF7F 0%, #00b359 100%); color: white; border-radius: 8px; border: none; padding: 10px 24px; font-size: 18px; font-weight: bold; width: 100%; transition: 0.3s; }
    .stButton>button:hover { transform: scale(1.02); box-shadow: 0px 4px 15px rgba(0, 255, 127, 0.5); color: white; }
    .result-box-approved { padding: 20px; border-radius: 10px; background-color: rgba(0, 255, 127, 0.1); border: 2px solid #00FF7F; text-align: center; height: 100%; }
    .result-box-rejected { padding: 20px; border-radius: 10px; background-color: rgba(255, 76, 76, 0.1); border: 2px solid #FF4C4C; text-align: center; height: 100%; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Load Model, Scaler & Setup History File (SMART PATHS)
# ==========================================
@st.cache_resource
def load_assets():
    try:
        # 1st Priority: Cloud Server Paths
        with open('Model/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('Model/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
    except FileNotFoundError:
        # 2nd Priority: Local VS Code Paths
        with open('../Model/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('../Model/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
    return model, scaler

try:
    model, scaler = load_assets()
except FileNotFoundError:
    st.error("⚠️ Error: Model files not found. Please train the model first.")
    st.stop()

# Smart Path logic for History CSV
HISTORY_FILE = 'Dataset/loan_approval_history.csv' if os.path.exists('Dataset') else '../Dataset/loan_approval_history.csv'

# Make sure directory exists locally just in case
os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True) 

if not os.path.exists(HISTORY_FILE):
    pd.DataFrame(columns=["Applicant Name", "Application Date", "Approval Time", "Loan Maturity Date", "Loan Amount ($k)"]).to_csv(HISTORY_FILE, index=False)

# ==========================================
# 3. Sidebar UI (Professional Navigation & Info)
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=100)
    st.title("Admin Panel")
    st.markdown("---")
    st.markdown("<h3 style='text-align: center;'>🧑‍💻 Lead Developers</h3>", unsafe_allow_html=True)
    
    # Glassmorphism Style Box for Names
    st.markdown("""
        <div style="
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(15px);
            -webkit-backdrop-filter: blur(15px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            padding: 15px;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0, 255, 127, 0.1);
            margin-bottom: 10px;
        ">
            <span style="color: #00FF7F; font-size: 22px; font-weight: 900; letter-spacing: 1px;">
                 Vishal Kashyp
            </span>
            # <br>
            # <span style="color: #A0AEC0; font-size: 18px; font-weight: bold;">&</span>
            # <br>
            # <span style="color: #00FF7F; font-size: 22px; font-weight: 900; letter-spacing: 1px;">
            #     Vinayak Pandey
            # </span>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<p style='text-align: center; color: #A0AEC0; font-size: 16px;'>Capstone Project</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.info("💡 **System Status:** Online 🟢")

# ==========================================
# 4. Main Page UI & Tabs
# ==========================================
st.markdown('<div class="main-title">🚀 FinTech Loan Approval Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-Powered Risk Assessment & Prediction System</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📝 Single Applicant Entry", "📁 Bulk Predict (CSV Upload)", "📜 Approval Log Data"])

# ------------------------------------------
# TAB 1: Single Applicant Entry
# ------------------------------------------
with tab1:
    st.markdown("### 📝 Applicant Details Form")
    
    top_col1, top_col2 = st.columns(2)
    with top_col1:
        applicant_name = st.text_input("Applicant Full Name", placeholder="Enter full name (e.g., John Doe)", max_chars=50)
    with top_col2:
        application_date = st.date_input("Application Date", value=datetime.now().date())
    
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
        applicant_income = st.number_input("Applicant Income ($)", min_value=1000, max_value=500000, value=5500, step=500)
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
        
    with col2:
        married = st.selectbox("Marital Status", ["Yes", "No"])
        self_employed = st.selectbox("Self Employed?", ["Yes", "No"])
        coapplicant_income = st.number_input("Co-Applicant Income ($)", min_value=0, max_value=500000, value=2000, step=500)
        
    with col3:
        dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
        loan_amount = st.number_input("Loan Amount (Thousands)", min_value=10.0, max_value=2000.0, value=150.0, step=10.0)
        loan_term = st.selectbox("Loan Term (Days)", [120, 180, 240, 300, 360, 480], index=4)
        credit_history = st.radio("Credit Guidelines Met?", ["Yes", "No"], horizontal=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🔍 ANALYZE & PREDICT"):
        current_datetime = datetime.now()
        
        if application_date < current_datetime.date():
            st.error(f"❌ **INVALID DATE DETECTED!** \nYou have selected **{application_date.strftime('%d-%m-%Y')}**, which is a past date. System only accepts present or future dates for new applications.")
            st.info(f"🕒 **System Exact Time right now:** {current_datetime.strftime('%A, %d %B %Y - %I:%M:%S %p')}")
        
        elif not applicant_name.strip():
            st.warning("⚠️ Please enter the Applicant's Name before predicting.")
            
        else:
            with st.spinner("Analyzing applicant risk profile..."):
                gen = 1 if gender == "Male" else 0
                mar = 1 if married == "Yes" else 0
                dep = 3 if dependents == "3+" else int(dependents)
                edu = 0 if education == "Graduate" else 1
                semp = 1 if self_employed == "Yes" else 0
                cred = 1 if credit_history == "Yes" else 0
                prop_mapping = {"Rural": 0, "Semiurban": 1, "Urban": 2}
                prop = prop_mapping[property_area]
                
                features = np.array([[gen, mar, dep, edu, semp, applicant_income, coapplicant_income, loan_amount, loan_term, cred, prop]])
                features_scaled = scaler.transform(features)
                
                prediction = model.predict(features_scaled)
                probabilities = model.predict_proba(features_scaled)[0]
                approval_prob = probabilities[1] * 100
                
                st.markdown("<br>", unsafe_allow_html=True)
                res_col1, res_col2 = st.columns([1, 1.5])
                
                with res_col1:
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number", value = approval_prob,
                        title = {'text': "Approval Probability %", 'font': {'size': 18, 'color': 'white'}},
                        number = {'suffix': "%", 'font': {'size': 35, 'color': '#00FF7F'}},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': "#00FF7F"}, 'bgcolor': "rgba(0,0,0,0)", 'borderwidth': 2, 'bordercolor': "gray",
                            'steps': [
                                {'range': [0, 40], 'color': "rgba(255, 76, 76, 0.3)"},
                                {'range': [40, 70], 'color': "rgba(255, 215, 0, 0.3)"},
                                {'range': [70, 100], 'color': "rgba(0, 255, 127, 0.3)"}
                            ],
                        }
                    ))
                    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
                    st.plotly_chart(fig, use_container_width=True)

                with res_col2:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if prediction[0] == 1:
                        time_str = current_datetime.strftime("%H:%M:%S")
                        date_str = application_date.strftime("%Y-%m-%d")
                        
                        # Dynamically calculating the exact maturity date based on the chosen Loan Term
                        maturity_date = application_date + timedelta(days=int(loan_term))
                        maturity_str = maturity_date.strftime("%d %B %Y")
                        
                        new_log = pd.DataFrame({"Applicant Name": [applicant_name], "Application Date": [date_str], "Approval Time": [time_str], "Loan Maturity Date": [maturity_str], "Loan Amount ($k)": [loan_amount]})
                        new_log.to_csv(HISTORY_FILE, mode='a', header=False, index=False)
                        
                        st.markdown(f"""
                            <div class="result-box-approved">
                                <h2 style="color: #00FF7F; margin-top: 0;">✅ LOAN APPROVED</h2>
                                <p style="color: white; font-size: 16px;">Applicant <b>{applicant_name}</b> is eligible for the loan.</p>
                                <p style="color: #00FF7F; font-size: 16px; margin-top: 5px;">Loan Term: <b>{loan_term} Days</b> | Repayment Date: <b>{maturity_str}</b></p>
                            </div>
                        """, unsafe_allow_html=True)
                        st.balloons()
                    else:
                        st.markdown(f"""
                            <div class="result-box-rejected">
                                <h2 style="color: #FF4C4C; margin-top: 0;">❌ LOAN REJECTED</h2>
                                <p style="color: white; font-size: 16px;">Applicant <b>{applicant_name}</b> does not meet the necessary criteria for approval at this time.</p>
                            </div>
                        """, unsafe_allow_html=True)

# ------------------------------------------
# TAB 2: Bulk Predict (Smart CSV Validation)
# ------------------------------------------
with tab2:
    st.markdown("### 📁 Upload Applicant Data (CSV)")
    st.info("Upload a CSV file containing applicant records. The system will automatically validate columns and generate predictions.")
    
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    
    if uploaded_file is not None:
        try:
            bulk_df = pd.read_csv(uploaded_file)
            required_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History', 'Property_Area']
            
            missing_cols = [col for col in required_cols if col not in bulk_df.columns]
            
            if len(missing_cols) > 0:
                st.error(f"❌ **Invalid CSV Format!** The file is missing mandatory columns: {', '.join(missing_cols)}")
                st.warning("Please upload a valid loan application dataset.")
            else:
                st.success("✅ CSV format validated! Ready for prediction.")
                
                temp_df = bulk_df.copy()
                temp_df['Gender'] = temp_df['Gender'].map({'Male': 1, 'Female': 0}).fillna(1)
                temp_df['Married'] = temp_df['Married'].map({'Yes': 1, 'No': 0}).fillna(0)
                temp_df['Dependents'] = temp_df['Dependents'].replace('3+', 3).fillna(0).astype(int)
                temp_df['Education'] = temp_df['Education'].map({'Not Graduate': 1, 'Graduate': 0}).fillna(0)
                temp_df['Self_Employed'] = temp_df['Self_Employed'].map({'Yes': 1, 'No': 0}).fillna(0)
                temp_df['Property_Area'] = temp_df['Property_Area'].map({'Rural': 0, 'Semiurban': 1, 'Urban': 2}).fillna(1)
                temp_df['Credit_History'] = temp_df['Credit_History'].fillna(1)
                temp_df.fillna(0, inplace=True)
                
                features = temp_df[required_cols].values
                features_scaled = scaler.transform(features)
                preds = model.predict(features_scaled)
                
                bulk_df['Predicted_Status'] = ["Approved" if p == 1 else "Rejected" for p in preds]
                
                st.markdown("#### 📊 Prediction Results:")
                st.dataframe(bulk_df.style.applymap(lambda x: "background-color: rgba(0, 255, 127, 0.2)" if x == "Approved" else ("background-color: rgba(255, 76, 76, 0.2)" if x == "Rejected" else ""), subset=['Predicted_Status']))
                
        except Exception as e:
            st.error("❌ Failed to process the file. Ensure it is a valid CSV dataset.")

# ------------------------------------------
# TAB 3: Approval Log Data
# ------------------------------------------
with tab3:
    st.markdown("### 📜 Automated Approval Logs")
    st.markdown("Below is the automated history of all approved loans, applicant names, timestamp, and loan maturity dates.")
    
    if os.path.exists(HISTORY_FILE):
        history_df = pd.read_csv(HISTORY_FILE)
        if len(history_df) > 0:
            st.dataframe(history_df, use_container_width=True)
            csv_data = history_df.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Log File", data=csv_data, file_name="loan_approvals.csv", mime="text/csv")
        else:
            st.info("No loans have been approved yet. Run some predictions first!")
    else:
        st.info("System log file is being initialized...")