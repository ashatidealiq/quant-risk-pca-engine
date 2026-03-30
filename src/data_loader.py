import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
    "JPM", "BAC", "GS", "V", "MA",
    "JNJ", "PFE", "MRK", "ABBV",
    "XOM", "CVX", "COP",
    "WMT", "PG", "KO", "PEP",
    "BA", "CAT", "GE",
    "SPY", "QQQ", "VTI"
]

n_days = 750
dates = pd.date_range('2022-01-01', periods=n_days, freq='B')

returns = pd.DataFrame(
    np.random.normal(0, 0.015, size=(n_days, len(tickers))), 
    index=dates, 
    columns=tickers
)

market_factor = np.random.normal(0, 0.01, n_days).cumsum() * 0.001
returns = returns + 0.6 * market_factor.reshape(-1, 1)

Path("data/raw").mkdir(parents=True, exist_ok=True)
returns.to_csv("data/raw/historical_prices.csv")

print("✅ Synthetic realistic data created")
print(f"Shape: {returns.shape[0]} days × {returns.shape[1]} assets")
print("Data saved to data/raw/historical_prices.csv")