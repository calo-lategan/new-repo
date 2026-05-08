# Bitcoin and Diverse Asset Trading Simulator

A sophisticated trading simulator that fetches real-world market data and uses Geometric Brownian Motion (GBM) to simulate future price paths and optimize trading strategies.

## Features
- **Diverse Portfolio**: Supports BTC-USD, ETH-USD, NVDA, AAPL, and SPY.
- **Real-World Integration**: Fetches 1 year of historical data using `yfinance` to calculate drift and volatility.
- **GBM Simulation**: Simulates 60 days of future prices.
- **Monte Carlo Optimization**: Runs 100 simulations per asset to find the best-performing strategy (Golden Cross or RSI) based on historical volatility profiles.
- **Backtesting**: Handles fractional shares and records all trades in a detailed daily ledger.
- **Performance Reporting**: Compares optimized strategies against a baseline Golden Cross (7/30) strategy.

## Setup Instructions for GitHub Codespaces

1. **Install Dependencies**:
   ```bash
   pip install yfinance pandas numpy
   ```

2. **Run the Simulator**:
   ```bash
   python3 trading_simulator.py
   ```

## Outputs
- **Terminal Summary**: A detailed report of each asset's performance and the overall portfolio return.
- **daily_ledger.csv**: A day-by-day record of all actions (Buy/Sell/Hold), prices, cash, holdings, and total value in both USD and AED.

## Configuration
The simulator starts with **100 AED** per asset. The simulation runs for **60 days** in the future based on the calculated drift and volatility from the last year of market data.
