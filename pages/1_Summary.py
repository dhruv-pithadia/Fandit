# ============================================
# pages/1_Summary.py — AI-Generated Strategy Insights (Elite Quant Edition)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import subprocess
import json
from datetime import datetime

# ============================================
# Utility Functions
# ============================================

@st.cache_data(show_spinner=False)
def load_returns(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    df = df.dropna(axis=1, how="all")
    return df

@st.cache_data(show_spinner=False)
def load_metadata(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Sector"] = df["Sector"].astype(str)
    df["Region"] = df["Region"].astype(str)
    return df

def compute_metrics(series_returns: pd.Series, freq_per_year=252) -> dict:
    r = series_returns.dropna()
    if r.empty:
        return {"CAGR": np.nan, "Volatility": np.nan, "Sharpe": np.nan}
    equity = (1 + r).cumprod()
    years = max((equity.index[-1] - equity.index[0]).days, 1) / 365.25
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std(ddof=0) * np.sqrt(freq_per_year)
    sharpe = (r.mean() * freq_per_year) / vol if vol > 0 else np.nan
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": sharpe}

# ============================================
# Bandit Algorithms
# ============================================

def run_epsilon_greedy(R, eps=0.1, seed=42):
    rng = np.random.default_rng(seed)
    T, K = R.shape
    Q, N = np.zeros(K), np.zeros(K)
    acts, rews = np.zeros(T, int), np.zeros(T)
    for t in range(T):
        a = rng.integers(0, K) if rng.random() < eps else int(np.argmax(Q))
        r = R[t, a]
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        acts[t], rews[t] = a, r
    return acts, rews, Q

def run_ucb1(R, c=2.0):
    T, K = R.shape
    Q, N = np.zeros(K), np.zeros(K)
    acts, rews = np.zeros(T, int), np.zeros(T)
    for a in range(min(K, T)):
        r = R[a, a]
        N[a], Q[a], acts[a], rews[a] = 1, r, a, r
    for t in range(K, T):
        ucb = Q + c * np.sqrt(np.log(t + 1) / np.maximum(N, 1))
        a = int(np.argmax(ucb))
        r = R[t, a]
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        acts[t], rews[t] = a, r
    return acts, rews, Q

def run_thompson_gaussian(R, prior_mu=0, prior_tau2=1, obs_var=1, seed=42):
    rng = np.random.default_rng(seed)
    T, K = R.shape
    mu, tau2 = np.full(K, prior_mu), np.full(K, prior_tau2)
    acts, rews = np.zeros(T, int), np.zeros(T)
    for t in range(T):
        theta = rng.normal(mu, np.sqrt(tau2))
        a = int(np.argmax(theta))
        r = R[t, a]
        prec_prior, prec_like = 1 / tau2[a], 1 / obs_var
        tau2_post = 1 / (prec_prior + prec_like)
        mu_post = tau2_post * (prec_prior * mu[a] + prec_like * r)
        mu[a], tau2[a], acts[t], rews[t] = mu_post, tau2_post, a, r
    return acts, rews, mu

# ============================================
# Ollama Integration
# ============================================

def check_ollama_server():
    """Check if Ollama server is reachable before generating summaries."""
    try:
        subprocess.check_output(
            ["curl", "-s", "http://127.0.0.1:11434/api/tags"], text=True, timeout=3
        )
        return True
    except Exception:
        return False

def ollama_summarize(model, algo, ticker, metrics):
    """Generate a natural-language summary using Ollama."""
    prompt = f"""
You are a senior quantitative analyst.
Explain why the {algo} algorithm selected the stock {ticker} as the optimal choice.
Use these metrics:
{json.dumps(metrics, indent=2)}
Provide a concise 3–4 sentence analysis focusing on performance, volatility, and risk-adjusted reward behavior.
Keep it in a professional, report-style tone.
"""
    try:
        output = subprocess.check_output(
            ["ollama", "run", model, prompt],
            text=True,
            timeout=45
        )
        return output.strip()
    except Exception as e:
        return f"[Ollama unavailable or model error: {e}]"

# ============================================
# Streamlit UI — Elite Quant Edition
# ============================================

st.set_page_config(page_title="Strategy Summary", layout="wide")

st.markdown("""
    <style>
        .stApp {background-color: #0E1117;}
        h1, h2, h3, h4, h5, h6 {color: #E6E6E6 !important;}
        .stMarkdown, .stCaption, .stText {color: #D0D0D0 !important;}
        .summary-box {
            background-color: #161A1D;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 25px;
            font-size: 15px;
            line-height: 1.5;
        }
    </style>
""", unsafe_allow_html=True)

st.title("Quantitative Strategy Summary")
st.caption("AI-generated rationale for algorithmic recommendations — powered by your local Llama 3.1 model via Ollama.")

# ============================================
# Data Loading
# ============================================

returns = load_returns("data/daily_returns.csv")
meta = load_metadata("data/stock_metadata.csv")

default_region = st.session_state.get("region", "India")
default_sector = st.session_state.get("sector", "Technology")

# Sidebar Controls
model_name = st.sidebar.text_input("Ollama Model Name", value="llama3.1")
region = st.sidebar.selectbox("Market", sorted(meta["Region"].unique()), index=0)
sector = st.sidebar.selectbox("Sector", sorted(meta["Sector"].unique()), index=0)

subset_meta = meta[(meta.Region == region) & (meta.Sector == sector)]
available = [t for t in subset_meta["Ticker"].tolist() if t in returns.columns]

if not available:
    st.error("No tickers available for this region/sector.")
    st.stop()

R_df = returns[available].dropna()
R = R_df.values
tickers = list(R_df.columns)

# ============================================
# Ollama Check
# ============================================

if not check_ollama_server():
    st.error("⚠️ Ollama server is not running. Please run `ollama serve` in a terminal and reload this page.")
    st.stop()

# ============================================
# Run Algorithms & Generate Summaries
# ============================================

results = []
for algo, runner in [
    ("Epsilon-Greedy", run_epsilon_greedy),
    ("UCB1", run_ucb1),
    ("Thompson Sampling", run_thompson_gaussian)
]:
    acts, rews, Q = runner(R)
    best_idx = int(np.argmax(Q))
    best_ticker = tickers[best_idx]
    metrics = compute_metrics(R_df[best_ticker])
    summary_text = ollama_summarize(model_name, algo, best_ticker, metrics)

    results.append({
        "Algorithm": algo,
        "Recommended Stock": best_ticker,
        "Metrics": metrics,
        "Summary": summary_text
    })

# ============================================
# Display Summaries
# ============================================

for res in results:
    st.markdown(f"## {res['Algorithm']}")
    st.markdown(f"**Recommended Stock:** `{res['Recommended Stock']}`")
    st.json(res["Metrics"])
    st.markdown(f"<div class='summary-box'>{res['Summary']}</div>", unsafe_allow_html=True)

st.caption(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — using `{model_name}` via local Ollama.")