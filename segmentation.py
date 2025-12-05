import streamlit as st 
import pandas as pd 
import numpy as np 
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

# Load models
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# Load dataset
df = pd.read_csv(r"customer_segmentation_with_pca.csv")

cluster_names = {
    0: "Dormant Low-Value Customers",
    1: "High-Value Loyal Spenders",
    2: "Engaged Multi-Channel Shoppers",
    3: "Premium High-Spenders",
    4: "Budget Minimal Shoppers",
    5: "Lapsed High-Value Customers"
}

df["ClusterName"] = df["Cluster"].map(cluster_names)

features = ["Age","Income","Total_Spending","NumWebPurchases",
            "NumStorePurchases","NumWebVisitsMonth","Recency"]

# PCA on dataset
X_scaled = scaler.transform(df[features])
pca = PCA(n_components=2)
pca_data = pca.fit_transform(X_scaled)

df["PCA1"] = pca_data[:, 0]
df["PCA2"] = pca_data[:, 1]

# UI
st.title("Customer Segmentation Dashboard")
st.write("Interactively explore customer segments and visualise predictions.")

# Sidebar segment card
st.sidebar.header("Segment Definitions")

segment_descriptions = {
    "Dormant Low-Value Customers": "Low engagement, rare purchases.",
    "High-Value Loyal Spenders": "Affluent and consistent multi-channel buyers.",
    "Engaged Multi-Channel Shoppers": "Active and recent purchasers across channels.",
    "Premium High-Spenders": "Wealthy, high-frequency purchasers with strong potential.",
    "Budget Minimal Shoppers": "Cautious, low-frequency buyers with low spend.",
    "Lapsed High-Value Customers": "Formerly strong buyers needing reactivation."
}

for name, desc in segment_descriptions.items():
    with st.sidebar.expander(f"{name}"):
        st.write(desc)

# User input
age = st.number_input("Age", min_value = 18, max_value = 100, value = 35)
income = st.number_input("Income", min_value = 0, max_value = 200000, value = 50000)
total_spending = st.number_input("Total Spending (Sum of Purchases)", min_value = 0, max_value = 5000, value = 1000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value = 0, max_value = 100, value = 10)
num_store_purchases = st.number_input("Number of Store Purchases", min_value = 0, max_value=100, value = 10)
num_web_visits = st.number_input("Number of Web Visits per Month", min_value = 0, max_value = 50, value = 3)
recency = st.number_input("Recency (Days since last purchase)", min_value= 0, max_value= 365, value = 30)

input_data = pd.DataFrame({
    "Age" : [age],
    "Income" : [income],
    "Total_Spending" : [total_spending],
    "NumWebPurchases" : [num_web_purchases],
    "NumStorePurchases" : [num_store_purchases],
    "NumWebVisitsMonth" : [num_web_visits],
    "Recency" :[recency]
})

input_scaled = scaler.transform(input_data)

cluster_names = {
    0: "Dormant Low-Value Customers",
    1: "High-Value Loyal Spenders",
    2: "Engaged Multi-Channel Shoppers",
    3: "Premium High-Spenders",
    4: "Budget Minimal Shoppers",
    5: "Lapsed High-Value Customers"
}

if st.button("Predict Segment"):

    pred_cluster = kmeans.predict(input_scaled)[0]
    pred_name = cluster_names[pred_cluster]

    st.success(f"### Predicted Segment: **{pred_name}**")
    st.info(segment_descriptions[pred_name])

    # PCA coords for predicted customer
    new_pca = pca.transform(input_scaled)
    x_new, y_new = new_pca[0]

    # Add centroids
    centroids = pca.transform(kmeans.cluster_centers_)

    # Create interactive plot
    fig = px.scatter(
        df,
        x="PCA1", y="PCA2",
        color="ClusterName",
        hover_data=["Age", "Income", "Total_Spending", "Recency"],
        title="Interactive PCA Segmentation Map",
        opacity=0.75,
    )

    # Add cluster density boundaries (premium look)
    fig.update_traces(marker=dict(size=7))

    fig.add_trace(go.Scatter(
        x=[x for x, y in centroids],
        y=[y for x, y in centroids],
        mode="markers+text",
        marker=dict(color="black", size=12, symbol="diamond"),
        text=[f"C{i}" for i in range(len(centroids))],
        textposition="top center",
        name="Cluster Centroids"
    ))

    # Highlight predicted customer
    fig.add_trace(go.Scatter(
        x=[x_new], y=[y_new],
        mode="markers+text",
        marker=dict(size=18, color="red", symbol="x"),
        text=["You"],
        textposition="bottom center",
        name="Predicted Customer"
    ))

    st.plotly_chart(fig, use_container_width=True)

page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #f5c396;
}
[data-testid="stSidebar"] {
    background-color: #f5fdc6;
}
</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

st.markdown("""
<style>
* {
    color: #41521f !important;
}
</style>
""", unsafe_allow_html=True)