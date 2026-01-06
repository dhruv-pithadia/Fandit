# ============================================
# build_dataset.py — Fetch 2024 stock data (US + India)
# ============================================

import yfinance as yf
import pandas as pd
import os

# === 1️⃣ Create folder ===
os.makedirs("data", exist_ok=True)

# === 2️⃣ Define diversified tickers ===
us_tickers = [
    # Technology
    "AAPL",  # Apple
    "MSFT",  # Microsoft
    "NVDA",  # Nvidia
    "GOOGL", # Alphabet
    # Financials
    "JPM",   # JPMorgan
    "BAC",   # Bank of America
    "GS",    # Goldman Sachs
    "C",     # Citigroup
    # Consumer Staples
    "KO",    # Coca-Cola
    "PG",    # Procter & Gamble
    "PEP",   # PepsiCo
    "WMT",   # Walmart
    # Healthcare
    "PFE",   # Pfizer
    "JNJ",   # Johnson & Johnson
    "MRK",   # Merck
    "UNH",   # UnitedHealth
    # Automotive / Industrial
    "TSLA",  # Tesla
    "GM",    # General Motors
    "F",     # Ford
    "CAT"    # Caterpillar
]

indian_tickers = [
    # Technology
    "TCS.NS", "INFY.NS", "WIPRO.NS", "TECHM.NS",
    # Financials
    "HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "AXISBANK.NS",
    # Energy
    "RELIANCE.NS", "ONGC.NS", "BPCL.NS", "TATAPOWER.NS",
    # Consumer / FMCG
    "ITC.NS", "HINDUNILVR.NS", "DABUR.NS", "NESTLEIND.NS",
    # Automotive
    "TATAMOTORS.NS", "M&M.NS", "BAJAJ-AUTO.NS", "EICHERMOT.NS"
]

all_tickers = us_tickers + indian_tickers

print(f"📊 Fetching data for {len(all_tickers)} tickers...")

# === 3️⃣ Download daily prices for the past 1 year ===
data = yf.download(
    tickers=all_tickers,
    start="2024-01-01",
    end="2025-01-01",
    progress=True,
    group_by="ticker",
    auto_adjust=True,
    threads=True
)

# === 4️⃣ Extract adjusted closing prices ===
close_data = pd.DataFrame()
for ticker in all_tickers:
    try:
        close_data[ticker] = data[ticker]["Close"]
    except Exception as e:
        print(f"⚠️ Skipping {ticker}: {e}")

# === 5️⃣ Compute daily returns ===
daily_returns = close_data.pct_change().dropna()

# === 6️⃣ Save to CSV ===
output_path = "data/daily_returns.csv"
daily_returns.to_csv(output_path)
print(f"✅ Saved daily returns to: {output_path}")
print(f"✅ Shape: {daily_returns.shape}")
print(f"✅ Columns ({len(daily_returns.columns)}): {list(daily_returns.columns)}")
print(daily_returns.head())