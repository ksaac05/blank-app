import streamlit as st
with open('streamlit_app.py', 'w') as f:
    f.write('''import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import datetime

st.set_page_config(page_title="Financial Dashboard", layout="wide")

st.title("📈 Stock Trend Analysis & Portfolio Dashboard")

# Diagnostic banner to confirm the script is active and running
st.success("Dashboard is successfully loaded! Use the sidebar options to configure tickers.")

# Sidebar parameters
st.sidebar.header("Configuration")
ticker = st.sidebar.text_input("Single Stock Ticker", "BAC").upper().strip()

# Portfolio configurations
st.sidebar.subheader("Portfolio Tickers & Weights")
portfolio_tickers_input = st.sidebar.text_input("Portfolio Tickers (comma-separated)", "AMZN, BAC, MO, GOOG, AAPL")
portfolio_weights_input = st.sidebar.text_input("Portfolio Weights (comma-separated)", "0.25, 0.15, 0.10, 0.20, 0.30")
benchmark_ticker = st.sidebar.text_input("Benchmark Ticker", "SPY").upper().strip()

try:
    tickers = [t.strip().upper() for t in portfolio_tickers_input.split(",") if t.strip()]
    weights = [float(w.strip()) for w in portfolio_weights_input.split(",") if w.strip()]
except Exception as e:
    st.sidebar.error(f"Error parsing tickers/weights: {e}")
    tickers, weights = [], []

tabs = st.tabs(["Single Stock Analysis", "Portfolio Dashboard"])

# TAB 1: Single Stock Analysis
with tabs[0]:
    st.header(f"Analysis for {ticker}")
    
    if not ticker:
        st.warning("Please enter a valid stock ticker in the sidebar.")
    else:
        with st.spinner(f"Fetching data for {ticker}..."):
            try:
                data = yf.download(ticker, start="2022-01-01", auto_adjust=True, progress=False)
                
                if data.empty:
                    st.error(f"No data returned for ticker '{ticker}'. Please verify the symbol on Yahoo Finance.")
                else:
                    # Simplify columns to single-level index if yfinance returned multi-index
                    if isinstance(data.columns, pd.MultiIndex):
                        data.columns = data.columns.get_level_values(0)
                    
                    price = data["Close"].squeeze()
                    
                    # Calculate Moving Averages
                    data["MA5"] = price.rolling(5).mean()
                    data["MA20"] = price.rolling(20).mean()
                    data["MA50"] = price.rolling(50).mean()
                    data["MA100"] = price.rolling(100).mean()
                    
                    latest_row = data.iloc[-1]
                    current_price = float(latest_row["Close"])
                    ma20 = float(latest_row["MA20"]) if not pd.isna(latest_row["MA20"]) else current_price
                    ma50 = float(latest_row["MA50"]) if not pd.isna(latest_row["MA50"]) else current_price
                    
                    if current_price > ma20 > ma50:
                        trend = "Strong Uptrend"
                    elif current_price < ma20 < ma50:
                        trend = "Strong Downtrend"
                    else:
                        trend = "Mixed Trend"
                    
                    # Calculate RSI
                    delta = price.diff()
                    gain = delta.clip(lower=0)
                    loss = -delta.clip(upper=0)
                    period = 14
                    avg_gain = pd.Series(np.nan, index=price.index)
                    avg_loss = pd.Series(np.nan, index=price.index)
                    avg_gain.iloc[period] = gain.iloc[1:period+1].mean()
                    avg_loss.iloc[period] = loss.iloc[1:period+1].mean()
                    for i in range(period + 1, len(price)):
                        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period-1) + gain.iloc[i]) / period
                        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period-1) + loss.iloc[i]) / period
                    rs = avg_gain / avg_loss
                    rsi = 100 - (100 / (1 + rs))
                    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
                    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
                    rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)
                    latest_rsi = rsi.iloc[-1]
                    
                    if pd.isna(latest_rsi):
                        rsi_status = "Insufficient Data"
                        latest_rsi = 50.0
                    elif latest_rsi > 70:
                        rsi_status = "Overbought"
                    elif latest_rsi < 30:
                        rsi_status = "Oversold"
                    else:
                        rsi_status = "Neutral"
                    
                    # Volatility
                    daily_returns = price.pct_change()
                    rolling_std = daily_returns.rolling(window=20).std()
                    annualized_volatility = rolling_std * np.sqrt(252)
                    latest_vol_pct = annualized_volatility.iloc[-1] * 100 if not pd.isna(annualized_volatility.iloc[-1]) else 0.0
                    
                    if latest_vol_pct > 40:
                        vol_class = "High"
                    elif latest_vol_pct > 25:
                        vol_class = "Medium"
                    else:
                        vol_class = "Low"
                        
                    # Recommendation System
                    if trend == "Strong Uptrend" and rsi_status != "Overbought":
                        recommendation = "BUY"
                        rec_reason = "The stock is in a strong uptrend and not currently overbought, presenting a good entry point."
                    elif trend == "Strong Downtrend" or rsi_status == "Overbought":
                        recommendation = "SELL"
                        rec_reason = "High risk detected due to either a strong downtrend or an overbought RSI condition."
                    else:
                        recommendation = "HOLD"
                        rec_reason = "Indicators are mixed or neutral (Trend is Mixed / RSI is Neutral), suggesting to wait for a clearer trend."
                    
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Price", f"${current_price:.2f}")
                    col2.metric("Trend", trend)
                    col3.metric("RSI (14)", f"{latest_rsi:.2f}", rsi_status)
                    col4.metric("Volatility", f"{latest_vol_pct:.2f}%", vol_class)
                    
                    st.info(f"**Recommendation: {recommendation}** - {rec_reason}")
                    
                    # MAs and Price Plot
                    fig_ma, ax_ma = plt.subplots(figsize=(10, 4))
                    ax_ma.plot(price, label="Price", color="black")
                    ax_ma.plot(data["MA5"], label="MA5")
                    ax_ma.plot(data["MA20"], label="MA20")
                    ax_ma.plot(data["MA50"], label="MA50")
                    ax_ma.plot(data["MA100"], label="MA100")
                    ax_ma.set_title("Price with Moving Averages")
                    ax_ma.legend()
                    st.pyplot(fig_ma)
                    plt.close(fig_ma)
                    
                    # RSI Plot
                    fig_rsi, ax_rsi = plt.subplots(figsize=(10, 3))
                    ax_rsi.plot(rsi, label="RSI", color="purple")
                    ax_rsi.axhline(70, color="red", linestyle="--")
                    ax_rsi.axhline(30, color="green", linestyle="--")
                    ax_rsi.set_ylim(0, 100)
                    ax_rsi.set_title("Relative Strength Index (RSI)")
                    st.pyplot(fig_rsi)
                    plt.close(fig_rsi)
            except Exception as e:
                st.error(f"An error occurred while analyzing {ticker}: {e}")

# TAB 2: Portfolio Dashboard
with tabs[1]:
    st.header("Portfolio Performance Dashboard")
    if not tickers or not weights:
        st.warning("Please define valid tickers and weights in the sidebar.")
    elif abs(sum(weights) - 1.0) > 0.001:
        st.error(f"Weights must sum to 1.0! Current sum: {sum(weights):.3f}")
    elif len(tickers) != len(weights):
        st.error(f"Number of tickers ({len(tickers)}) and weights ({len(weights)}) must match!")
    else:
        portfolio = dict(zip(tickers, weights))
        all_tickers = tickers + [benchmark_ticker]
        
        end_date = datetime.datetime.now()
        start_date = end_date - datetime.timedelta(days=365)
        
        with st.spinner("Calculating portfolio performance..."):
            try:
                historical_data = yf.download(all_tickers, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), auto_adjust=True, progress=False)
                
                if historical_data.empty:
                    st.error("Could not retrieve historical data for the portfolio tickers.")
                else:
                    # Fix MultiIndex Columns if they exist
                    portfolio_prices = historical_data["Close"]
                    if isinstance(portfolio_prices, pd.DataFrame) and isinstance(portfolio_prices.columns, pd.MultiIndex):
                        portfolio_prices.columns = portfolio_prices.columns.get_level_values(0)
                    
                    daily_returns_all = portfolio_prices.pct_change().dropna()
                    
                    # Guard for empty returns dataframe
                    if daily_returns_all.empty:
                        st.error("No alignment in price updates over the past 1 year for these assets.")
                    else:
                        stock_returns = daily_returns_all[tickers]
                        benchmark_returns = daily_returns_all[benchmark_ticker]
                        ordered_weights = [portfolio[t] for t in stock_returns.columns]
                        portfolio_returns = stock_returns.dot(ordered_weights)
                        
                        returns_df = stock_returns.copy()
                        returns_df["Portfolio"] = portfolio_returns
                        returns_df["Benchmark"] = benchmark_returns
                        
                        portfolio_total_return = (1 + returns_df["Portfolio"]).prod() - 1
                        benchmark_total_return = (1 + returns_df["Benchmark"]).prod() - 1
                        relative_performance = portfolio_total_return - benchmark_total_return
                        
                        portfolio_ann_vol = returns_df["Portfolio"].std() * np.sqrt(252)
                        benchmark_ann_vol = returns_df["Benchmark"].std() * np.sqrt(252)
                        
                        portfolio_ann_return = (1 + portfolio_total_return) ** (252 / len(returns_df)) - 1
                        benchmark_ann_return = (1 + benchmark_total_return) ** (252 / len(returns_df)) - 1
                        
                        portfolio_sharpe = portfolio_ann_return / portfolio_ann_vol if portfolio_ann_vol != 0 else 0
                        benchmark_sharpe = benchmark_ann_return / benchmark_ann_vol if benchmark_ann_vol != 0 else 0
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Portfolio Return", f"{portfolio_total_return * 100:.2f}%")
                        col2.metric("Benchmark (SPY) Return", f"{benchmark_total_return * 100:.2f}%")
                        col3.metric("Active Return", f"{relative_performance * 100:+.2f}%")
                        
                        col4, col5 = st.columns(2)
                        col4.metric("Portfolio Sharpe (Rf=0%)", f"{portfolio_sharpe:.2f}")
                        col5.metric("Benchmark Sharpe", f"{benchmark_sharpe:.2f}")
                        
                        # Cumulative performance plot
                        cumulative_returns = (1 + returns_df).cumprod() - 1
                        fig_cum, ax_cum = plt.subplots(figsize=(10, 4))
                        ax_cum.plot(cumulative_returns["Portfolio"] * 100, label="Portfolio", color="blue")
                        ax_cum.plot(cumulative_returns["Benchmark"] * 100, label="Benchmark (SPY)", color="red", linestyle="--")
                        ax_cum.set_ylabel("Cumulative Return (%)")
                        ax_cum.legend()
                        st.pyplot(fig_cum)
                        plt.close(fig_cum)
            except Exception as e:
                st.error(f"An error occurred while loading the portfolio: {e}")
''')
print("streamlit_app.py file written successfully!")
import time
import subprocess

# 1. Install Streamlit and localtunnel
print("Installing requirements...")
!pip install streamlit --quiet
!npm install -g localtunnel --quiet

# 2. Start the Streamlit server in the background on port 8501
print("Starting Streamlit server in the background...")
subprocess.Popen(["streamlit", "run", "streamlit_app.py", "--server.port", "8501"])

# Wait for Streamlit server to spin up fully
time.sleep(5)

# 3. Retrieve your external IP address
# You must copy this IP and paste it into the tunnel web page as the password if prompted!
print("\n--- IMPORTANT ACCESS DETAILS ---")
print("Your Tunnel Password / Endpoint IP is:")
!curl -s ipv4.icanhazip.com
print("--------------------------------\n")

# 4. Expose the port with npx -y localtunnel to avoid interactive prompts
print("Launching localtunnel... Click the link that appears below to view your dashboard:")
!npx -y localtunnel --port 8501
