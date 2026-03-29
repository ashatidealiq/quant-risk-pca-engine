import yfinance as yf
import pandas as pd
from pathlib import Path
import time

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",   # Tech
    "JPM", "BAC", "GS", "V", "MA",                              # Finance
    "JNJ", "PFE", "MRK", "ABBV",                                # Healthcare
    "XOM", "CVX", "COP",                                        # Energy
    "WMT", "PG", "KO", "PEP",                                   # Consumer
    "BA", "CAT", "GE",                                          # Industrials
    "SPY", "QQQ", "VTI"                                         # Broad market ETFs
]

print(f"Downloading data for {len(tickers)} tickers in batches...")

# Download in small batches to avoid rate limit
batch_size = 8
all_data = []

for i in range(0, len(tickers), batch_size):
    batch = tickers[i:i+batch_size]
    print(f"Downloading batch {i//batch_size + 1}: {batch}")
    data = yf.download(batch, period="2y", interval="1d", auto_adjust=True)["Adj Close"]
    all_data.append(data)
    time.sleep(2)  # small pause to stay under rate limit

# Combine all batches
final_data = pd.concat(all_data, axis=1)

# Save
Path("data/raw").mkdir(parents=True, exist_ok=True)
final_data.to_csv("data/raw/historical_prices.csv")

print("\n✅ Success! Data downloaded and saved to data/raw/historical_prices.csv")
print(f"Shape: {final_data.shape[0]} days × {final_data.shape[1]} assets")