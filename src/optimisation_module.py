import pandas as pd
import numpy as np
import cvxpy as cp
from src.pca_module import load_portfolio_data, compute_covariance_matrix

def optimise_portfolio(target_return: float = 0.08, max_vol: float = 0.18):
    """Mean-variance optimisation with risk constraints"""
    returns = load_portfolio_data()
    cov_matrix = compute_covariance_matrix(returns)
    mu = np.array(returns.mean() * 252) * 1.5   # slight scaling for synthetic data

    n = len(mu)
    w = cp.Variable(n)
    
    objective = cp.Maximize(mu @ w)
    
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        cp.quad_form(w, cov_matrix) <= max_vol**2,
        mu @ w >= target_return
    ]
    
    prob = cp.Problem(objective, constraints)
    prob.solve()          # <-- removed explicit ECOS solver
    
    if prob.status != 'optimal':
        return None, None, None
    
    weights = w.value
    portfolio_vol = np.sqrt(weights.T @ cov_matrix @ weights)
    portfolio_return = mu @ weights
    
    return weights, portfolio_vol, portfolio_return