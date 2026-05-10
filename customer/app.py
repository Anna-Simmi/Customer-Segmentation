# ==========================================
# FILE: app.py
# Customer Segmentation Prediction App
# ==========================================

# Import Libraries
import streamlit as st
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="Customer Segmentation",
    layout="centered"
)

# ==========================================
# Title
# ==========================================
st.title("Customer Segmentation using K-Means")

st.write("""
Enter customer details to predict the customer segment.
""")

# ==========================================
# Load Dataset
# ==========================================
dataset = pd.read_csv("Mall_Customers.csv")

# ==========================================
# Select Features
# ==========================================
X = dataset[['Annual Income (k$)', 'Spending Score (1-100)']]

# ==========================================
# Feature Scaling
# ==========================================
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==========================================
# Train KMeans Model
# ==========================================
kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    random_state=42,
    n_init=10
)

kmeans.fit(X_scaled)

# ==========================================
# User Inputs
# ==========================================
income = st.slider(
    "Select Annual Income (k$)",
    min_value=0,
    max_value=150,
    value=50
)

spending = st.slider(
    "Select Spending Score (1-100)",
    min_value=1,
    max_value=100,
    value=50
)

# ==========================================
# Prediction
# ==========================================
if st.button("Predict Cluster"):

    # Create Input Data
    new_customer = pd.DataFrame({
        'Annual Income (k$)': [income],
        'Spending Score (1-100)': [spending]
    })

    # Scale Input
    new_customer_scaled = scaler.transform(new_customer)

    # Predict Cluster
    prediction = kmeans.predict(new_customer_scaled)

    cluster = prediction[0]

    # Cluster Labels
    cluster_labels = {
        0: "Standard Customers",
        1: "High Income - High Spending",
        2: "Low Income - Low Spending",
        3: "High Income - Low Spending",
        4: "Low Income - High Spending"
    }

    # Display Result
    st.success(f"Customer belongs to Cluster: {cluster}")

    st.info(f"Customer Type: {cluster_labels[cluster]}")

# ==========================================
# Footer
# ==========================================
st.markdown("---")

