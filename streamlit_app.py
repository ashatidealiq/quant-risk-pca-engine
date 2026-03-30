import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.pca_module import load_portfolio_data, compute_covariance_matrix, run_pca, risk_contribution
from src.optimisation_module import optimise_portfolio

st.set_page_config(page_title="Quant Risk & Optimisation", layout="wide")
st.title("📊 Quant Risk Engine + Portfolio Optimiser")
st.caption("CQF Projects • Projects 1 & 2")

returns = load_portfolio_data()
tickers = returns.columns.tolist()

tab1, tab2, tab3 = st.tabs(["Covariance & PCA", "Portfolio Optimisation", "Risk Contribution"])

with tab1:
    st.subheader("Annualised Covariance Matrix")
    cov_matrix = compute_covariance_matrix(returns)
    fig = px.imshow(cov_matrix, x=tickers, y=tickers, text_auto=".2f", color_continuous_scale="RdBu_r", height=700)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Portfolio Optimisation")
    col1, col2 = st.columns(2)
    with col1:
        target_ret = st.slider("Target Annual Return", 0.05, 0.25, 0.12, 0.01)
    with col2:
        max_vol = st.slider("Max Annual Volatility", 0.10, 0.30, 0.18, 0.01)
    
    if st.button("Optimise Portfolio"):
        weights, port_vol, port_ret = optimise_portfolio(target_ret, max_vol)
        if weights is not None:
            st.success(f"Optimal Portfolio → Return: {port_ret:.1%} | Volatility: {port_vol:.1%}")
            opt_df = pd.DataFrame({"Asset": tickers, "Weight": weights}).sort_values("Weight", ascending=False)
            st.plotly_chart(px.pie(opt_df, names="Asset", values="Weight"), use_container_width=True)
        else:
            st.error("Optimisation failed - try different constraints")

with tab3:
    st.subheader("Risk Contribution (Equal Weight Portfolio)")
    eq_weights = np.ones(len(tickers)) / len(tickers)
    cov_matrix = compute_covariance_matrix(returns)
    risk_contrib = risk_contribution(eq_weights, cov_matrix)
    contrib_df = pd.DataFrame({"Asset": tickers, "Risk %": risk_contrib * 100}).sort_values("Risk %", ascending=False)
    st.plotly_chart(px.bar(contrib_df, x="Asset", y="Risk %"), use_container_width=True)