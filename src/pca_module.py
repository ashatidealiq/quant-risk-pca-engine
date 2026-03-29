import pandas as pd
import numpy as np
from pathlib import Path

def load_portfolio_data():
    """Load historical prices and compute daily returns"""
    data = pd.read_csv("data/raw/historical_prices.csv", index_col=0, parse_dates=True)
    returns = data.pct_change().dropna()
    return returns

def compute_covariance_matrix(returns: pd.DataFrame):
    """Compute annualised covariance matrix using NumPy"""
    cov_matrix = returns.cov() * 252  # annualised
    return cov_matrix.values

def run_pca(cov_matrix: np.ndarray, n_components: int = 5):
    """Run PCA using NumPy (no external libraries)"""
    # Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Sort by descending eigenvalue
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Explained variance
    total_var = np.sum(eigenvalues)
    explained_variance_ratio = eigenvalues / total_var
    
    return {
        "eigenvalues": eigenvalues[:n_components],
        "eigenvectors": eigenvectors[:, :n_components],
        "explained_variance_ratio": explained_variance_ratio[:n_components],
        "cumulative_explained_variance": np.cumsum(explained_variance_ratio)[:n_components]
    }

def risk_contribution(portfolio_weights: np.ndarray, cov_matrix: np.ndarray):
    """Calculate marginal and total risk contribution per asset"""
    portfolio_vol = np.sqrt(portfolio_weights.T @ cov_matrix @ portfolio_weights)
    marginal_risk = (cov_matrix @ portfolio_weights) / portfolio_vol
    total_risk_contribution = portfolio_weights * marginal_risk
    return total_risk_contribution / portfolio_vol  # percentage contribution

if __name__ == "__main__":
    returns = load_portfolio_data()
    cov_matrix = compute_covariance_matrix(returns)
    pca_results = run_pca(cov_matrix)
    
    print("✅ PCA completed")
    print(f"Top 5 explained variance ratios: {pca_results['explained_variance_ratio']}")