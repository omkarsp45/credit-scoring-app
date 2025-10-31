import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO

# Core Classes (from your POC; enhanced MLModel with real training)
class User:
    def __init__(self, user_id, name):
        self.user_id = user_id
        self.name = name
        self.transaction_history = []
        self.credit_score = 0.0

    def add_transaction(self, transaction):
        self.transaction_history.append(transaction)

class Transaction:
    def __init__(self, trans_id, amount, timestamp, category, high_value=False):
        self.trans_id = trans_id
        self.amount = amount
        self.timestamp = timestamp
        self.category = category
        self.high_value = high_value

class DataAnalyzer:
    @staticmethod
    def normalize_data(transactions):
        if not transactions:
            return {'avg_amount': 0.0, 'count': 0.0, 'high_value_ratio': 0.0}
        
        amounts = np.array([t.amount for t in transactions])
        count = len(transactions)
        high_value_count = sum(1 for t in transactions if t.high_value)
        
        avg_amount = np.mean(amounts)
        high_value_ratio = high_value_count / count if count > 0 else 0.0
        
        avg_amount_norm = min(avg_amount / 10000.0, 1.0)
        count_norm = min(count / 50.0, 1.0)
        
        return {
            'avg_amount': avg_amount_norm,
            'count': count_norm,
            'high_value_ratio': high_value_ratio
        }

    @staticmethod
    def extract_features(df):
        # For CSV upload: Extract similar features
        df['avg_amount'] = df.groupby('user_id')['amount'].transform('mean') / 10000.0
        df['count'] = df.groupby('user_id')['amount'].transform('count') / 50.0
        df['high_value_ratio'] = df.groupby('user_id')['high_value'].transform('mean')
        return df[['user_id', 'avg_amount', 'count', 'high_value_ratio', 'target']]  # Assume 'target' is risk label

class MLModel:
    def __init__(self):
        self.model = None
        self.is_trained = False

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        self.is_trained = True
        return acc

    def predict_score(self, features):
        if not self.is_trained:
            # Fallback rule-based (your original)
            avg = features['avg_amount']
            count_norm = features['count']
            high_ratio = features['high_value_ratio']
            score = 0.2 * avg + 0.5 * count_norm + 0.3 * (1 - high_ratio)
            return min(max(score, 0.0), 1.0) * 100
        else:
            # Real ML: Predict risk prob, map to score (0-100)
            prob = self.model.predict_proba([[features['avg_amount'], features['count'], features['high_value_ratio']]])[0][1]  # Prob of low-risk
            return prob * 100

class CreditScoring:
    def __init__(self, ml_model):
        self.ml_model = ml_model

    def generate_score(self, user):
        features = DataAnalyzer.normalize_data(user.transaction_history)
        user.credit_score = self.ml_model.predict_score(features)
        return user.credit_score

    def analyze_behavior(self, user):
        return "Low-risk" if user.credit_score > 50 else "High-risk"

    def recommend_micro_loan(self, user):
        return self.analyze_behavior(user) == "Low-risk"

class LoanService:
    def __init__(self, credit_scoring):
        self.credit_scoring = credit_scoring

    def check_eligibility(self, user):
        self.credit_scoring.generate_score(user)
        risk = self.credit_scoring.analyze_behavior(user)
        eligible = self.credit_scoring.recommend_micro_loan(user)
        return user.credit_score, risk, eligible

# Streamlit App
st.set_page_config(page_title="AI Credit Scoring Dashboard", layout="wide")
st.title("�� AI-Based Credit Scoring Module")
st.markdown("---")

# Sidebar: Controls & Upload
st.sidebar.header("Controls")
uploaded_file = st.sidebar.file_uploader("Upload Kaggle CSV (for batch training/scoring)", type=['csv'])
train_mode = st.sidebar.checkbox("Enable Real ML Training (on uploaded data)")

# Initialize Session State
if 'users' not in st.session_state:
    st.session_state.users = {
        1: User(1, "Alice"),
        2: User(2, "Bob")
    }
    # Sample Data
    st.session_state.users[1].add_transaction(Transaction(1, 200.0, "2025-10-01", "Groceries", False))
    st.session_state.users[1].add_transaction(Transaction(2, 150.0, "2025-10-02", "Utilities", False))
    st.session_state.users[1].add_transaction(Transaction(3, 180.0, "2025-10-03", "Groceries", False))
    st.session_state.users[2].add_transaction(Transaction(4, 5000.0, "2025-10-01", "Electronics", True))
    st.session_state.users[2].add_transaction(Transaction(5, 200.0, "2025-10-05", "Dining", False))

if 'ml_model' not in st.session_state:
    st.session_state.ml_model = MLModel()
if 'credit_scoring' not in st.session_state:
    st.session_state.credit_scoring = CreditScoring(st.session_state.ml_model)
if 'loan_service' not in st.session_state:
    st.session_state.loan_service = LoanService(st.session_state.credit_scoring)

# Train on Upload
if uploaded_file and train_mode:
    df = pd.read_csv(uploaded_file)
    features_df = DataAnalyzer.extract_features(df)
    X = features_df[['avg_amount', 'count', 'high_value_ratio']]
    y = (features_df['target'] == 'Low-risk').astype(int)  # Assume binary target
    acc = st.session_state.ml_model.train(X, y)
    st.sidebar.success(f"✅ Trained on {len(df)} rows | Accuracy: {acc:.2f}")
    st.session_state.credit_scoring = CreditScoring(st.session_state.ml_model)  # Re-init

# Main Dashboard
col1, col2 = st.columns([1, 2])
with col1:
    selected_user_id = st.selectbox("Select User", options=list(st.session_state.users.keys()), format_func=lambda x: st.session_state.users[x].name)
    current_user = st.session_state.users[selected_user_id]
    score, risk, eligible = st.session_state.loan_service.check_eligibility(current_user)
    
    st.metric("Credit Score", f"{score:.0f}/100", delta=None)
    st.metric("Risk Level", risk, delta=None)
    st.metric("Loan Eligible", "✅ Yes" if eligible else "❌ No", delta=None)

with col2:
    # Gauge Chart for Score
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Risk Gauge"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "green" if score > 50 else "red"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 100], 'color': "lightgreen"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50}}))
    st.plotly_chart(fig_gauge, use_container_width=True)

# Transaction Table & Add Form
st.subheader("Transaction History")
trans_df = pd.DataFrame([
    {'ID': t.trans_id, 'Amount': t.amount, 'Category': t.category, 'High-Value': t.high_value, 'Timestamp': t.timestamp}
    for t in current_user.transaction_history
])
st.dataframe(trans_df, use_container_width=True)

with st.expander("Add New Transaction (Dynamic Update)"):
    col_a, col_b, col_c = st.columns(3)
    with col_a: amount = st.number_input("Amount ($)", min_value=0.0, value=100.0)
    with col_b: category = st.text_input("Category", value="Other")
    with col_c: high_value = st.checkbox("High-Value")
    if st.button("Add & Re-Score"):
        trans_id = len(current_user.transaction_history) + 1
        new_trans = Transaction(trans_id, amount, "2025-10-31", category, high_value)
        current_user.add_transaction(new_trans)
        st.session_state.loan_service.check_eligibility(current_user)
        st.rerun()

# Batch Scoring (from Upload)
if uploaded_file:
    st.subheader("Batch Scoring on Uploaded Data")
    features_df = DataAnalyzer.extract_features(pd.read_csv(uploaded_file))
    if st.session_state.ml_model.is_trained:
        features_df['predicted_score'] = features_df.apply(lambda row: st.session_state.ml_model.predict_score({
            'avg_amount': row['avg_amount'], 'count': row['count'], 'high_value_ratio': row['high_value_ratio']
        }), axis=1)
        features_df['risk'] = features_df['predicted_score'].apply(lambda s: "Low-risk" if s > 50 else "High-risk")
        st.dataframe(features_df)
        
        # Eligibility Pie Chart
        elig_df = features_df['risk'].value_counts().reset_index()
        fig_pie = px.pie(elig_df, values='count', names='risk', title="Risk Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # Download
        csv = features_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Scored Report", csv, "credit_scores.csv", "text/csv")

st.markdown("---")
st.caption("Powered by your UML design: DataAnalyzer → MLModel → CreditScoring → LoanService | Train with Kaggle datasets above!")
