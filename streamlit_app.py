import streamlit as st
Final Project: Stock Trend Analysis and Portfolio Performance Dashboard Using Python

Part 1: Individual Stock Analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf


ticker = "BAC"
data = yf.download(ticker,period = "6mo",auto_adjust=False)
data.tail(1)

# Plot the price trajectory

data["Close"].plot()
plt.show()

# To calculate the MA (Moving Average)

data["MA5"] = data["Close"].rolling(5).mean()
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()
data["MA100"] = data["Close"].rolling(100).mean()

data.head()

# Golden cross is when your 50 Day MA  crosses above the 100 Day MA ( Bullish Market)

plt.figure(figsize=(12,6))
plt.plot(data["Close"],label ="Price")
plt.plot(data["MA5"],label ="MA5")
plt.plot(data["MA20"],label ="MA20")
plt.plot(data["MA50"],label ="MA50")
plt.plot(data["MA100"],label ="MA100")

plt.legend()
plt.title("Moving Averages vs Price With Golden Cross")
plt.show()

# Identify the stock trend using the rules

# Extract the latest available values as scalars
latest_row = data.iloc[-1]
current_price = float(latest_row["Close"].item() if hasattr(latest_row["Close"], 'item') else latest_row["Close"])
ma20 = float(latest_row["MA20"].item() if hasattr(latest_row["MA20"], 'item') else latest_row["MA20"])
ma50 = float(latest_row["MA50"].item() if hasattr(latest_row["MA50"], 'item') else latest_row["MA50"])

# Apply the rules to identify the trend
if current_price > ma20 > ma50:
    trend = "Strong Uptrend"
elif current_price < ma20 < ma50:
    trend = "Strong Downtrend"
else:
    trend = "Mixed Trend"

# Print the results
print(f"Latest Date: {data.index[-1].strftime('%Y-%m-%d')}")
print(f"Current Price: {current_price:.2f}")
print(f"20-Day MA: {ma20:.2f}")
print(f"50-Day MA: {ma50:.2f}")
print(f"Identified Trend: {trend}")

# Step 1: Download historical stock prices
data = yf.download(
    ticker,
    start="2022-01-01",
    auto_adjust=True,
    progress=False
)

price = data["Close"].squeeze()

# Step 2: Calculate daily price changes
delta = price.diff()

# Step 3: Separate gains and losses
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

# Step 4: Calculate 14-day RSI (Wilder's method)
period = 14

avg_gain = pd.Series(np.nan, index=price.index)
avg_loss = pd.Series(np.nan, index=price.index)

avg_gain.iloc[period] = gain.iloc[1:period+1].mean()
avg_loss.iloc[period] = loss.iloc[1:period+1].mean()

for i in range(period + 1, len(price)):
    avg_gain.iloc[i] = (
        avg_gain.iloc[i-1] * (period-1) + gain.iloc[i]
    ) / period

    avg_loss.iloc[i] = (
        avg_loss.iloc[i-1] * (period-1) + loss.iloc[i]
    ) / period

rs = avg_gain / avg_loss
rsi = 100 - (100 / (1 + rs))

# Handle zero average losses or gains
rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0)
rsi = rsi.mask((avg_gain == 0) & (avg_loss == 0), 50)

# Step 5: Plot price and RSI
fig, axes = plt.subplots(
    2, 1, figsize=(12, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]}
)

axes[0].plot(price, label=f"{ticker} Price")
axes[0].set_title(f"{ticker} Stock Price")
axes[0].set_ylabel("Price ($)")
axes[0].legend()

axes[1].plot(rsi, label="RSI (14)", color="purple")
axes[1].axhline(70, color="red", linestyle="--",
                label="Overbought (70)")
axes[1].axhline(30, color="green", linestyle="--",
                label="Oversold (30)")
axes[1].axhline(50, color="gray", linestyle=":")
axes[1].set_ylim(0, 100)
axes[1].set_ylabel("RSI")
axes[1].set_xlabel("Date")
axes[1].legend()

plt.tight_layout()
plt.show()

# Interpret the Relative Strength Index (RSI)

# Extract the latest RSI value
latest_rsi = rsi.iloc[-1]

# Apply the interpretation rules
if latest_rsi > 70:
    rsi_status = "Overbought"
elif latest_rsi < 30:
    rsi_status = "Oversold"
else:
    rsi_status = "Neutral"

# Print the results
print(f"Latest Date: {rsi.index[-1].strftime('%Y-%m-%d')}")
print(f"Latest RSI (14): {latest_rsi:.2f}")
print(f"RSI Interpretation: {rsi_status}")

# Calculate 20-day annualized volatility using daily returns

# 1. Compute daily percentage returns
daily_returns = price.pct_change()

# 2. Calculate rolling 20-day standard deviation of daily returns
rolling_std = daily_returns.rolling(window=20).std()

# 3. Annualize the volatility (assuming 252 trading days in a year)
annualized_volatility = rolling_std * np.sqrt(252)

# 4. Extract latest volatility value
latest_vol = annualized_volatility.iloc[-1] * 100

print(f"Latest Date: {annualized_volatility.index[-1].strftime('%Y-%m-%d')}")
print(f"Latest 20-day Annualized Volatility: {latest_vol:.2f}%")

# 5. Plot the annualized volatility
plt.figure(figsize=(12, 5))
plt.plot(annualized_volatility * 100, label="20-day Annualized Volatility", color="orange")
plt.title(f"{ticker} 20-Day Annualized Volatility Over Time")
plt.ylabel("Volatility (%)")
plt.xlabel("Date")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

# Classify volatility based on the rules

# Extract latest annualized volatility as percentage
latest_vol_pct = annualized_volatility.iloc[-1] * 100

# Classify volatility
if latest_vol_pct > 40:
    vol_class = "High"
elif latest_vol_pct > 25:
    vol_class = "Medium"
else:
    vol_class = "Low"

# Print the classification
print(f"Latest Date: {annualized_volatility.index[-1].strftime('%Y-%m-%d')}")
print(f"Latest 20-day Annualized Volatility: {latest_vol_pct:.2f}%")
print(f"Volatility Classification: {vol_class}")

# Final Trading Recommendation based on combined indicators

# Retrieve current states from the notebook
print("=== Summary of Indicators ===")
print(f"Stock Trend:  {trend}")
print(f"RSI Status:   {rsi_status} ({latest_rsi:.2f})")
print(f"Volatility:   {vol_class} ({latest_vol_pct:.2f}%)")
print("=============================")

# Combined logic for recommendation
if trend == "Strong Uptrend" and rsi_status != "Overbought":
    recommendation = "Buy"
elif trend == "Strong Downtrend" or rsi_status == "Overbought":
    recommendation = "Sell"
else:
    recommendation = "Hold"

# Display recommendation with reasoning
print(f"\nFinal Recommendation: {recommendation.upper()}")
if recommendation == "Buy":
    print("Reason: The stock is in a strong uptrend and not currently overbought, presenting a good entry point.")
elif recommendation == "Sell":
    print("Reason: High risk detected due to either a strong downtrend or an overbought RSI condition.")
else:
    print("Reason: Indicators are mixed or neutral (Trend is Mixed / RSI is Neutral), suggesting to wait for a clearer trend.")

Part 2: Portfolio Performance Dashboard

tickers = ["AMZN", "BAC", "MO", "GOOG", "AAPL"]

# Define portfolio weights for the selected tickers (must sum to 1.00)
weights = [0.25, 0.15, 0.10, 0.20, 0.30]

# Create a dictionary to map tickers to their weights
portfolio = dict(zip(tickers, weights))

# Display the portfolio configuration and verify the sum
print("=== Portfolio Allocation ===")
for ticker, weight in portfolio.items():
    print(f"{ticker}: {weight * 100:.1f}%")

total_weight = sum(portfolio.values())
print(f"============================")
print(f"Total Weight: {total_weight:.2f}")

# Select and download a benchmark ETF
benchmark_ticker = "SPY"

# Download historical data for the benchmark ETF
benchmark_data = yf.download(
    benchmark_ticker,
    start="2022-01-01",
    auto_adjust=True,
    progress=False
)

# Extract the Close price as a Series
benchmark_price = benchmark_data["Close"].squeeze()

# Print summary statistics to verify
print(f"=== Benchmark Selected: {benchmark_ticker} ===")
print(f"Start Date: {benchmark_price.index[0].strftime('%Y-%m-%d')}")
print(f"End Date:   {benchmark_price.index[-1].strftime('%Y-%m-%d')}")
print(f"Latest Price: ${benchmark_price.iloc[-1]:.2f}")

# Download 1 year of historical price data for all portfolio stocks and the benchmark
import datetime

# Define the list of all tickers (portfolio stocks + benchmark)
all_tickers = tickers + [benchmark_ticker]

# Calculate start and end dates for a 1-year historical period
end_date = datetime.datetime.now()
start_date = end_date - datetime.timedelta(days=365)

# Download data using yfinance
print(f"Downloading 1 year of data for: {all_tickers}")
historical_data = yf.download(
    all_tickers,
    start=start_date.strftime('%Y-%m-%d'),
    end=end_date.strftime('%Y-%m-%d'),
    auto_adjust=True,
    progress=False
)

# Extract Close/Adj Close prices
portfolio_prices = historical_data["Close"]

# Print confirmation and first few rows
print("\nDownload complete. Historical price preview (Close prices):")
print(portfolio_prices.head())

# Calculate daily returns for individual stocks, the portfolio, and the benchmark

# 1. Calculate daily returns for all tickers (portfolio stocks + benchmark)
daily_returns_all = portfolio_prices.pct_change().dropna()

# 2. Extract individual stock returns and benchmark returns
stock_returns = daily_returns_all[tickers]
benchmark_returns = daily_returns_all[benchmark_ticker]

# 3. Calculate the weighted portfolio returns
# Aligning the weights with the order of columns in stock_returns
ordered_weights = [portfolio[ticker] for ticker in stock_returns.columns]
portfolio_returns = stock_returns.dot(ordered_weights)

# Create a consolidated DataFrame of returns for review
returns_df = stock_returns.copy()
returns_df["Portfolio"] = portfolio_returns
returns_df["Benchmark (SPY)"] = benchmark_returns

# Print the first few rows of the returns
print("=== Daily Returns Preview ===")
print(returns_df.head())

# Verify that the calculation is complete
print(f"\nSuccessfully calculated returns for {len(returns_df)} trading days.")

# 1. Compute cumulative returns to get the total return over the period
# Since returns are daily, cumulative return is the product of (1 + daily_return) - 1
portfolio_total_return = (1 + returns_df["Portfolio"]).prod() - 1
benchmark_total_return = (1 + returns_df["Benchmark (SPY)"]).prod() - 1

# 2. Outperformance or underperformance
relative_performance = portfolio_total_return - benchmark_total_return

# 3. Calculate annualized volatility (assuming 252 trading days)
portfolio_ann_vol = returns_df["Portfolio"].std() * np.sqrt(252)
benchmark_ann_vol = returns_df["Benchmark (SPY)"].std() * np.sqrt(252)

# 4. Calculate Sharpe Ratio (assuming risk-free rate is 0% for simplicity)
# Sharpe Ratio = (Annualized Return - Risk-Free Rate) / Annualized Volatility
# First, we calculate the annualized return
portfolio_ann_return = (1 + portfolio_total_return) ** (252 / len(returns_df)) - 1
benchmark_ann_return = (1 + benchmark_total_return) ** (252 / len(returns_df)) - 1

portfolio_sharpe = portfolio_ann_return / portfolio_ann_vol
benchmark_sharpe = benchmark_ann_return / benchmark_ann_vol

# Print the results in a formatted output
print("=== Portfolio Performance Metrics ===")
print(f"Portfolio Total Return:          {portfolio_total_return * 100:.2f}%")
print(f"Benchmark Total Return (SPY):    {benchmark_total_return * 100:.2f}%")
print(f"Active Return (Relative Performance): {relative_performance * 100:+.2f}%")
print("-------------------------------------")
print(f"Portfolio Annualized Volatility: {portfolio_ann_vol * 100:.2f}%")
print(f"Benchmark Annualized Volatility: {benchmark_ann_vol * 100:.2f}%")
print("-------------------------------------")
print(f"Portfolio Sharpe Ratio (Rf=0%):  {portfolio_sharpe:.2f}")
print(f"Benchmark Sharpe Ratio (Rf=0%):  {benchmark_sharpe:.2f}")

# 1. Compute cumulative daily returns for visualization
cumulative_returns = (1 + returns_df).cumprod() - 1

# 2. Plot the cumulative performance comparison
plt.figure(figsize=(12, 6))
plt.plot(cumulative_returns["Portfolio"] * 100, label="My Weighted Portfolio", color="blue", linewidth=2)
plt.plot(cumulative_returns["Benchmark (SPY)"] * 100, label="Benchmark (SPY)", color="red", linestyle="--", linewidth=2)
plt.title("Cumulative Portfolio Performance vs Benchmark (1-Year)", fontsize=14)
plt.ylabel("Cumulative Return (%)", fontsize=12)
plt.xlabel("Date", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 3. Print a structural comparative summary
print("=== Performance Comparison Summary ===")
print(f"Underperformance Gap:             {relative_performance * 100:.2f}%")
print(f"Portfolio Volatility Premium:     {(portfolio_ann_vol - benchmark_ann_vol) * 100:+.2f}% (Higher risk than benchmark)")
print(f"Sharpe Ratio Efficiency Deficit:  {portfolio_sharpe - benchmark_sharpe:.2f} (Unit of return per unit of risk)")
print("======================================")

# Programmatic interpretation of the performance data

print("=== Portfolio Performance Interpretation ===\n")

# 1. Absolute performance evaluation
if portfolio_total_return > benchmark_total_return:
    print(f"1. Portfolio Performance: Above Benchmark")
    print(f"   - The portfolio generated a total return of {portfolio_total_return * 100:.2f}%, outperforming SPY ({benchmark_total_return * 100:.2f}%) by {relative_performance * 100:+.2f}%.")
else:
    print(f"1. Portfolio Performance: Below Benchmark")
    print(f"   - The portfolio generated a total return of {portfolio_total_return * 100:.2f}%, underperforming SPY ({benchmark_total_return * 100:.2f}%) by {relative_performance * 100:+.2f}%.")

# 2. Risk evaluation
vol_diff = portfolio_ann_vol - benchmark_ann_vol
print(f"\n2. Volatility and Risk Profile:")
print(f"   - Portfolio Volatility: {portfolio_ann_vol * 100:.2f}%")
print(f"   - Benchmark Volatility: {benchmark_ann_vol * 100:.2f}%")
if vol_diff > 0:
    print(f"   - Note: The portfolio was {vol_diff * 100:.2f}% more volatile than the market benchmark, indicating higher historical price fluctuations.")
else:
    print(f"   - Note: The portfolio achieved a lower risk profile than the market, with {abs(vol_diff) * 100:.2f}% less volatility.")

# 3. Risk-Adjusted Return (Sharpe Ratio)
print(f"\n3. Risk-Adjusted Efficiency:")
print(f"   - Portfolio Sharpe Ratio: {portfolio_sharpe:.2f}")
print(f"   - Benchmark Sharpe Ratio: {benchmark_sharpe:.2f}")
if portfolio_sharpe > benchmark_sharpe:
    print(f"   - The portfolio achieved a higher Sharpe ratio, indicating superior efficiency in generating return per unit of risk taken.")
else:
    print(f"   - The portfolio achieved a lower Sharpe ratio, meaning it was less efficient than a simple passive investment in SPY.")

# 4. Final Verdict
print("\n=== Final Verdict ===")
if portfolio_total_return > benchmark_total_return and portfolio_sharpe > benchmark_sharpe:
    print("The portfolio performed exceptionally well! It beat the benchmark on both absolute returns and risk-adjusted efficiency.")
elif portfolio_total_return > benchmark_total_return:
    print("The portfolio performed well on an absolute basis (higher returns), but required taking on disproportionately higher volatility.")
else:
    print("The portfolio did not perform well compared to the market. A simple investment in the SPY benchmark would have delivered more optimal returns and risk management.")


