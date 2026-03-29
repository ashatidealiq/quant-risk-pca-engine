import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Import our PCA module
from src.pca_module import load_portfolio_data, compute_covariance_matrix, run_pca, risk_contribution

st.set_page_config(page_title="PCA Risk Engine", layout="wide")
st.title("PCA & Covariance Matrix Risk Engine")

# Load data
returns = load_portfolio_data()
tickers = returns.columns.tolist()

# Sidebar - Portfolio weights
st.sidebar.header("Portfolio Weights")
weights_dict = {}
for ticker in tickers:
    weights_dict[ticker] = st.sidebar.slider(ticker, 0.0, 1.0, 1.0/len(tickers), 0.01)

portfolio_weights = np.array(list(weights_dict.values()))
portfolio_weights = portfolio_weights / portfolio_weights.sum()  # normalise

# Main calculations
cov_matrix = compute_covariance_matrix(returns)
pca_results = run_pca(cov_matrix, n_components=8)
risk_contrib = risk_contribution(portfolio_weights, cov_matrix)

# Tabs
tab1, tab2, tab3 = st.tabs(["Covariance Heatmap", "PCA Analysis", "Risk Contribution"])

with tab1:
    st.subheader("Annualised Covariance Matrix")
    fig = px.imshow(
        cov_matrix,
        x=tickers,
        y=tickers,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        height=800,
        aspect="auto"
    )
    fig.update_layout(
        title="Annualised Covariance Matrix",
        xaxis_title="Assets",
        yaxis_title="Assets",
        xaxis_tickangle=-45
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("PCA - Explained Variance")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(x=[f"PC{i+1}" for i in range(len(pca_results["explained_variance_ratio"]))],
                     y=pca_results["explained_variance_ratio"],
                     labels={"x": "Principal Component", "y": "Explained Variance Ratio"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.metric("Cumulative Explained Variance (top 5 PCs)", 
                  f"{pca_results['cumulative_explained_variance'][4]:.1%}")

with tab3:
    st.subheader("Risk Contribution per Asset")
    contrib_df = pd.DataFrame({
        "Asset": tickers,
        "Risk Contribution (%)": risk_contrib * 100
    }).sort_values("Risk Contribution (%)", ascending=False)
    
    fig = px.bar(contrib_df, x="Asset", y="Risk Contribution (%)", text_auto=True)
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("Built as Streamlit app • Demo purposes only")