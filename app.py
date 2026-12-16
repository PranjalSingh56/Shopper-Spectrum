import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(
    page_title="Customer Segmentation & Product Recommender",
    page_icon="📊",
    layout="wide"
)

# --- CACHED MODEL LOADING ---
@st.cache_resource
def load_assets():
    try:
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('kmeans_model.pkl', 'rb') as f:
            kmeans = pickle.load(f)
        with open('item_similarity_df.pkl', 'rb') as f:
            similarity_df = pickle.load(f)
        return scaler, kmeans, similarity_df
    except FileNotFoundError as e:
        st.error(f"Asset loading failed: {e}. Ensure scaler.pkl, kmeans_model.pkl, and item_similarity_df.pkl are in the same folder.")
        return None, None, None

scaler, kmeans, similarity_df = load_assets()

# --- TITLE & DESCRIPTION ---
st.title("📊 Customer Insights & Recommender Dashboard")
st.markdown("Predict customer segments in real-time and discover highly correlated product recommendations.")

tab1, tab2 = st.tabs(["🎯 Real-Time Customer Profiling", "🛍️ Collaborative Recommender"]) 

# --- TAB 1: CUSTOMER SEGMENTATION ---
with tab1:
    st.header("Predict Customer Segment")
    st.write("Enter the RFM metric variables below to identify the customer profile group:")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        recency = st.number_input("Recency (Days since last purchase)", min_value=0, max_value=375, value=15, step=1)
    with col2:
        frequency = st.number_input("Frequency (Number of distinct invoices)", min_value=1, max_value=210, value=22, step=1)
    with col3:
        monetary = st.number_input("Monetary Spend ($ Total Purchase Value)", min_value=0.1, max_value=280000.0, value=12709.0, step=10.0)
        
    if st.button("Run Profile Classification") and scaler is not None:
        # Construct dataframe to maintain feature name alignment and avoid warnings
        input_df = pd.DataFrame([[recency, frequency, monetary]], columns=['Recency', 'Frequency', 'Monetary'])
        
        # Standardize and Predict
        scaled_input = scaler.transform(input_df)
        predicted_cluster = kmeans.predict(scaled_input)[0]
        
        # Define Segment Mappings
        segment_labels = {
            0: ('Occasional', 'Frequent visits but moderate spend values.'),
            1: ('At-Risk', 'High dormant days, low purchase count.'),
            2: ('High-Value', 'Extremely high value, loyal, and recurring purchases.'),
            3: ('Regular', 'Consistent transactional patterns with solid value.')
        }
        
        label, description = segment_labels.get(predicted_cluster, ('Unknown', 'No metadata profile.'))
        
        # Output visual containers
        st.success(f"### Prediction Result: **{label}** (Cluster {predicted_cluster})")
        st.info(f"**Profile Details**: {description}")

# --- TAB 2: PRODUCT RECOMMENDATIONS ---
with tab2:
    st.header("Collaborative Product Recommender")
    if similarity_df is not None:
        available_products = similarity_df.index.tolist()
        selected_product = st.selectbox("Select a Product to generate similarities for:", available_products)
        
        top_n = st.slider("Number of Recommendations", min_value=3, max_value=10, value=5)
        
        if st.button("Generate Recommendations"):
            sim_scores = similarity_df[selected_product].sort_values(ascending=False)
            # Exclude the exact target product from its own recommendations list
            recommendations = sim_scores.iloc[1:top_n+1]
            
            st.write(f"### Highly correlated items purchased with **'{selected_product}'**:")
            for i, (item, score) in enumerate(recommendations.items(), 1):
                st.write(f"{i}. **{item}** (Similarity score: {score:.3f})")
    else:
        st.warning("Recommender model asset not loaded.")
