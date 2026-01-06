# ============================================
# dashboard.py — RL Bandit Dashboard (Elite Quant Edition)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import json
import os

# ============================================
# Utility Functions
# ============================================

@st.cache_data(show_spinner=False)
def load_returns(path: str) -> pd.DataFrame:
    """Load historical daily returns CSV."""
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    df = df.dropna(axis=1, how="all")
    return df

@st.cache_data(show_spinner=False)
def load_metadata(path: str) -> pd.DataFrame:
    """Load stock metadata CSV."""
    df = pd.read_csv(path)
    df["Sector"] = df["Sector"].astype(str)
    df["Region"] = df["Region"].astype(str)
    return df

def align_and_filter(returns: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    tickers = [t for t in tickers if t in returns.columns]
    return returns[tickers].dropna(how="any")

def rolling_standardize(df: pd.DataFrame, window: int) -> pd.DataFrame:
    m = df.rolling(window).mean()
    s = df.rolling(window).std(ddof=0)
    z = (df - m) / s
    return z.dropna()

def rolling_sharpe_like(df: pd.DataFrame, window: int) -> pd.DataFrame:
    m = df.rolling(window).mean()
    s = df.rolling(window).std(ddof=0)
    sharpe_like = (m / s)
    return sharpe_like.dropna()

def compute_metrics(series_returns: pd.Series, freq_per_year=252) -> dict:
    r = series_returns.dropna()
    if r.empty:
        return {"CAGR": np.nan, "Volatility": np.nan, "Sharpe": np.nan, "Max Drawdown": np.nan}
    equity = (1 + r).cumprod()
    years = max((equity.index[-1] - equity.index[0]).days, 1) / 365.25
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std(ddof=0) * np.sqrt(freq_per_year)
    sharpe = (r.mean() * freq_per_year) / vol if vol > 0 else np.nan
    roll_max = equity.cummax()
    dd = equity / roll_max - 1
    mdd = dd.min()
    return {"CAGR": cagr, "Volatility": vol, "Sharpe": sharpe, "Max Drawdown": mdd}

def apply_transaction_costs(daily_rewards: np.ndarray, chosen_arms: np.ndarray, cost_per_switch: float) -> np.ndarray:
    if cost_per_switch <= 0:
        return daily_rewards
    daily = daily_rewards.copy()
    switches = (np.r_[[-1], chosen_arms[:-1]] != chosen_arms)
    switches[0] = False
    daily[switches] -= cost_per_switch
    return daily

# ============================================
# Bandit Algorithms
# ============================================

def run_epsilon_greedy(R: np.ndarray, eps: float = 0.1, seed: int = 42):
    rng = np.random.default_rng(seed)
    T, K = R.shape
    Q = np.zeros(K)
    N = np.zeros(K)
    acts = np.zeros(T, dtype=int)
    rews = np.zeros(T)
    for t in range(T):
        if rng.random() < eps:
            a = rng.integers(0, K)
        else:
            a = int(np.argmax(Q))
        r = R[t, a]
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        acts[t] = a
        rews[t] = r
    return acts, rews, Q

def run_ucb1(R: np.ndarray, c: float = 2.0):
    T, K = R.shape
    Q = np.zeros(K)
    N = np.zeros(K)
    acts = np.zeros(T, dtype=int)
    rews = np.zeros(T)
    t0 = min(K, T)
    for a in range(t0):
        r = R[a, a]
        N[a] += 1
        Q[a] = r
        acts[a] = a
        rews[a] = r
    for t in range(t0, T):
        ucb = Q + c * np.sqrt(np.log(t + 1) / np.maximum(N, 1))
        a = int(np.argmax(ucb))
        r = R[t, a]
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        acts[t] = a
        rews[t] = r
    return acts, rews, Q

def run_thompson_gaussian(R: np.ndarray, prior_mu=0.0, prior_tau2=1.0, obs_var=1.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    T, K = R.shape
    mu = np.full(K, prior_mu, dtype=float)
    tau2 = np.full(K, prior_tau2, dtype=float)
    acts = np.zeros(T, dtype=int)
    rews = np.zeros(T)
    for t in range(T):
        theta = rng.normal(mu, np.sqrt(tau2))
        a = int(np.argmax(theta))
        r = R[t, a]
        prec_prior = 1.0 / tau2[a]
        prec_like = 1.0 / obs_var
        tau2_post = 1.0 / (prec_prior + prec_like)
        mu_post = tau2_post * (prec_prior * mu[a] + prec_like * r)
        mu[a] = mu_post
        tau2[a] = tau2_post
        acts[t] = a
        rews[t] = r
    return acts, rews, mu

# ============================================
# UI CONFIG
# ============================================

st.set_page_config(page_title="RL Bandit Dashboard", layout="wide")

st.markdown("""
<style>
.stApp {background-color: #0E1117;}
h1, h2, h3, h4, h5, h6 {color: #E6E6E6 !important;}
.stMarkdown, .stCaption, .stText {color: #D0D0D0 !important;}
.stDataFrame {background-color: #161A1D;}
.stDownloadButton button {background-color: #1E88E5; color: white; border-radius: 5px;}
.stDownloadButton button:hover {background-color: #1565C0;}
</style>
""", unsafe_allow_html=True)

st.title("📈 RL Bandit Stock Selection Dashboard")
st.caption("AI-driven Reinforcement Learning for Adaptive Stock Selection and Validation")

# ============================================
# Load Data
# ============================================

returns = load_returns("data/daily_returns.csv")
meta = load_metadata("data/stock_metadata.csv")

# ============================================
# Sidebar Controls
# ============================================

st.sidebar.header("Market & Sector Selection")
region = st.sidebar.selectbox("Market", sorted(meta["Region"].unique()))
sector = st.sidebar.selectbox("Sector", sorted(meta["Sector"].unique()))

subset_meta = meta[(meta.Region == region) & (meta.Sector == sector)]
available = [t for t in subset_meta["Ticker"].tolist() if t in returns.columns]

if not available:
    st.warning("No overlapping tickers between metadata and your returns file.")
    st.stop()

st.sidebar.markdown(f"**Tickers in Scope:** {', '.join(available)}")

st.sidebar.header("Preprocessing Options")
reward_mode = st.sidebar.selectbox("Reward Signal", ["Raw daily return", "Rolling z-score", "Rolling Sharpe-like"])
window = st.sidebar.slider("Rolling Window (days)", 5, 60, 20)
tx_cost = st.sidebar.number_input("Transaction Cost per Switch", value=0.0005, step=0.0001, format="%.4f")

st.sidebar.header("Algorithm Configuration")
algo = st.sidebar.selectbox("Algorithm", ["ε-Greedy", "UCB1", "Thompson Sampling"])
eps = st.sidebar.slider("ε (for ε-Greedy)", 0.01, 0.5, 0.10, 0.01)
ucb_c = st.sidebar.slider("UCB Exploration Constant (c)", 0.5, 4.0, 2.0, 0.1)
ts_prior_mu = st.sidebar.number_input("TS Prior μ", value=0.0, step=0.01)
ts_prior_tau2 = st.sidebar.number_input("TS Prior τ²", value=1.0, step=0.1)
ts_obs_var = st.sidebar.number_input("TS Observation Variance", value=1.0, step=0.1)
live_mode = st.sidebar.toggle("Enable Live Inference", value=True)

# ============================================
# Preprocess Data
# ============================================

sub = align_and_filter(returns, available)
if reward_mode == "Raw daily return":
    R_df = sub.copy()
elif reward_mode == "Rolling z-score":
    R_df = rolling_standardize(sub, window)
else:
    R_df = rolling_sharpe_like(sub, window)

if R_df.empty:
    st.error("After preprocessing, no valid data remains. Adjust parameters.")
    st.stop()

tickers_scope = list(R_df.columns)
R = R_df.values
dates = R_df.index

# ============================================
# Run Bandit Algorithm
# ============================================

if algo == "ε-Greedy":
    acts, rews, Q = run_epsilon_greedy(R, eps=eps, seed=7)
elif algo == "UCB1":
    acts, rews, Q = run_ucb1(R, c=ucb_c)
else:
    acts, rews, Q = run_thompson_gaussian(R, prior_mu=ts_prior_mu, prior_tau2=ts_prior_tau2, obs_var=ts_obs_var, seed=7)

rews_net = apply_transaction_costs(rews, acts, cost_per_switch=tx_cost)

# ============================================
# Live Inference
# ============================================

if live_mode:
    st.subheader("Live Inference — Recommended Stock")
    last_date = R_df.index[-1].strftime("%Y-%m-%d")
    best_today_idx = int(np.argmax(Q))
    best_today = tickers_scope[best_today_idx]
    st.success(f"As of {last_date}: **{best_today}** is recommended for {sector} ({region})")

# ============================================
# Performance Visualization
# ============================================

chosen_tickers = [tickers_scope[i] for i in acts]
strategy_returns = pd.Series(rews_net, index=dates, name="Strategy")
eq_daily = R_df.mean(axis=1).rename("EqualWeight")
best_ticker = sub.mean().idxmax()
best_daily = sub[best_ticker].reindex(dates).dropna().rename(f"BestSingle({best_ticker})")

comp = pd.concat([strategy_returns, eq_daily, best_daily], axis=1).dropna()
metrics = {
    "Strategy": compute_metrics(comp["Strategy"]),
    "EqualWeight": compute_metrics(comp["EqualWeight"]),
    comp.columns[2]: compute_metrics(comp.iloc[:, 2]),
}
metrics_df = pd.DataFrame(metrics).T.round(4)

st.markdown("---")
col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Cumulative Return Comparison")
    cum = (1 + comp).cumprod() - 1
    st.line_chart(cum)
with col2:
    st.subheader("Performance Metrics")
    st.dataframe(metrics_df, width='content')

if comp.columns[-1].startswith("BestSingle"):
    regret = (comp.iloc[:, -1] - comp["Strategy"]).cumsum()
    st.subheader("Cumulative Regret vs Best Single Stock")
    st.line_chart(regret.rename("Regret"))

st.subheader("Portfolio Selection Frequency")
counts = pd.Series(acts).value_counts().sort_index()
counts.index = [tickers_scope[i] for i in counts.index]
share = (counts / counts.sum()).sort_values(ascending=False)
st.bar_chart(share)

# ============================================
# Validation Section — Comparing with Ground Truth
# ============================================

st.markdown("---")
st.subheader("📊 Validation — How True Are the Recommendations?")
st.caption("We compare each predicted stock's daily reward with its actual next-day market return to test accuracy.")

validation = pd.DataFrame({
    "Date": dates,
    "ChosenTicker": chosen_tickers,
    "PredictedReturn": strategy_returns.values
}).set_index("Date")

validation["ActualReturnNextDay"] = [
    returns.loc[date + pd.Timedelta(days=1), ticker]
    if date + pd.Timedelta(days=1) in returns.index else np.nan
    for date, ticker in zip(validation.index, validation["ChosenTicker"])
]

validation["Hit"] = np.sign(validation["PredictedReturn"]) == np.sign(validation["ActualReturnNextDay"])
accuracy = validation["Hit"].mean() * 100
correlation = validation["PredictedReturn"].corr(validation["ActualReturnNextDay"])
avg_realized = validation["ActualReturnNextDay"].mean()

st.metric("Prediction Accuracy", f"{accuracy:.2f}%")
st.metric("Correlation (Predicted vs Actual)", f"{correlation:.2f}")
st.metric("Avg Realized Return", f"{avg_realized:.4f}")

st.line_chart(validation[["PredictedReturn", "ActualReturnNextDay"]])

st.download_button(
    "Download Validation Report (CSV)",
    data=validation.to_csv().encode("utf-8"),
    file_name="validation_report.csv",
    mime="text/csv"
)

# ============================================
# AI Summary Section
# ============================================

def check_ollama_server():
    try:
        subprocess.check_output(
            ["curl", "-s", "http://127.0.0.1:11434/api/tags"], text=True, timeout=3
        )
        return True
    except Exception:
        return False

def ollama_summarize(model, algo, ticker, metrics):
    prompt = f"""
You are a financial strategist summarizing a stock selection result.
The {algo} algorithm has recommended {ticker}.
Performance metrics:
{json.dumps(metrics, indent=2)}

Explain why this algorithm prefers this stock — focus on stability, volatility, and return.
End with one takeaway: short-term, long-term, or risk-averse investor.
"""
    try:
        result = subprocess.check_output(["ollama", "run", "llama3.1", prompt], text=True, timeout=45)
        return result.strip()
    except Exception as e:
        return f"[Error: Ollama not reachable → {e}]"

def ollama_final_verdict(model, summaries):
    prompt = f"""
You are a portfolio strategist. Below are summaries from three algorithms:
{json.dumps(summaries, indent=2)}
Write a 3–5 line final verdict for investors highlighting:
- short-term pick
- long-term pick
- safest pick
"""
    try:
        result = subprocess.check_output(["ollama", "run", "llama3.1", prompt], text=True, timeout=45)
        return result.strip()
    except Exception as e:
        return f"[Error: Ollama not reachable → {e}]"

st.markdown("---")
st.subheader("🤖 AI-Generated Summaries (Llama 3.1)")

if st.button("Generate Summary", use_container_width=True):
    with st.spinner("Generating AI summaries via Llama 3.1... ⏳"):
        if not check_ollama_server():
            st.error("⚠️ Ollama is not running. Please run `ollama serve`.")
        else:
            algorithms = [
                ("ε-Greedy", run_epsilon_greedy, {"eps": eps}),
                ("UCB1", run_ucb1, {"c": ucb_c}),
                ("Thompson Sampling", run_thompson_gaussian, {
                    "prior_mu": ts_prior_mu, "prior_tau2": ts_prior_tau2, "obs_var": ts_obs_var
                }),
            ]

            summaries = []
            for name, func, params in algorithms:
                acts_, rews_, Q_ = func(R, **params)
                best_idx = int(np.argmax(Q_))
                best_ticker_ = tickers_scope[best_idx]
                metrics_ = compute_metrics(R_df[best_ticker_])
                summary_text = ollama_summarize("llama3.1", name, best_ticker_, metrics_)
                summaries.append({
                    "Algorithm": name,
                    "Recommended Stock": best_ticker_,
                    "Metrics": metrics_,
                    "AI Summary": summary_text
                })

            df_summary = pd.DataFrame([
                {"Algorithm": s["Algorithm"], "Recommended Stock": s["Recommended Stock"]} for s in summaries
            ])
            st.dataframe(df_summary, width="stretch")

            for s in summaries:
                st.markdown(f"### {s['Algorithm']}")
                st.markdown(f"**Stock:** `{s['Recommended Stock']}`")
                st.markdown(
                    f"<div style='background:#161A1D;padding:15px;border-radius:8px;'>"
                    f"{s['AI Summary']}</div>", unsafe_allow_html=True
                )

            st.markdown("---")
            st.subheader("📊 Final AI Verdict")
            verdict = ollama_final_verdict("llama3.1", summaries)
            st.markdown(
                f"<div style='background:#0f1318;padding:18px;border-radius:10px;border:1px solid #2a2d32;'>"
                f"<b>AI Verdict:</b><br>{verdict}</div>", unsafe_allow_html=True
            )

            st.success("✅ AI summaries and final verdict generated successfully!")