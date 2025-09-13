import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


# 1. Page Config & Header
st.set_page_config(page_title="ChurnBrain", layout="wide")

st.title("🧠 ChurnBrain")
st.markdown("""
Predict which customers are most likely to churn.  
Upload your own customer dataset, or test with a sample.
""")


# 2. Build Synthetic Training Data (Demo Model)
def build_demo_data(n=1000):
    np.random.seed(42)
    data = pd.DataFrame({
        "tenure": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(20, 120, n),
        "contract": np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.6, 0.25, 0.15]),
        "support_calls": np.random.poisson(2, n),
        "churn": np.random.choice([0, 1], n, p=[0.73, 0.27])  # 27% churn rate
    })
    return data

demo_data = build_demo_data()
X = pd.get_dummies(demo_data.drop("churn", axis=1), drop_first=True)
y = demo_data["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)


# 3. Single-Customer Prediction
st.header("🔍 Predict One Customer")

with st.form("single_customer_form"):
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 10.0, 200.0, 70.0)
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    support_calls = st.slider("Support Calls (last 90 days)", 0, 15, 1)
    submitted = st.form_submit_button("Predict Churn")

if submitted:
    single_df = pd.DataFrame({
        "tenure": [tenure],
        "monthly_charges": [monthly_charges],
        "contract": [contract],
        "support_calls": [support_calls]
    })
    single_df_enc = pd.get_dummies(single_df).reindex(columns=X.columns, fill_value=0)
    prob = model.predict_proba(single_df_enc)[0][1]
    st.metric("Churn Probability", f"{prob:.2%}")


# 4. Batch Predictions
st.header("📂 Batch Upload")

uploaded_file = st.file_uploader("Upload a CSV with customer data", type=["csv"])

if uploaded_file:
    user_data = pd.read_csv(uploaded_file)
    user_data_enc = pd.get_dummies(user_data).reindex(columns=X.columns, fill_value=0)
    preds = model.predict(user_data_enc)
    probs = model.predict_proba(user_data_enc)[:, 1]
    results = user_data.copy()
    results["churn_prediction"] = preds
    results["churn_probability"] = probs

    st.dataframe(results.head())

    # Download predictions
    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Predictions", csv, "churn_predictions.csv", "text/csv")


# 5. Model Metrics
st.header("📊 Model Performance (Demo Data)")

y_pred = model.predict(X_test)
y_probs = model.predict_proba(X_test)[:, 1]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2f}")
col2.metric("Precision", f"{precision_score(y_test, y_pred):.2f}")
col3.metric("Recall", f"{recall_score(y_test, y_pred):.2f}")
col4.metric("ROC-AUC", f"{roc_auc_score(y_test, y_probs):.2f}")

st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.ylabel("True")
plt.xlabel("Predicted")
st.pyplot(fig)


# 6. About
st.header("ℹ️ About")
st.markdown("""
**ChurnBrain** helps businesses reduce churn by predicting which customers are at risk of leaving.  

- **Single-customer check:** Enter details manually to get churn probability.  
- **Batch mode:** Upload CSV to score multiple customers at once.  
- **Export:** Download churn predictions for your records.  

Demo model trained on synthetic data.  
Real-world version can be trained on the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
""")
