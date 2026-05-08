# Bitcoin and Diverse Asset Trading Simulator (Visual Edition)

A sophisticated trading simulator with a visual dashboard, using real-world market data and Geometric Brownian Motion (GBM) to simulate future price paths and optimize trading strategies across multiple timeframes.

## Features
- **Visual Dashboard**: Interactive UI built with Streamlit and Plotly.
- **Multi-Timeframe Analysis**: Loops and tests strategies for 1 Day, 1 Week, 1 Month, 3 Months, 6 Months, and 1 Year.
- **Diverse Portfolio**: Supports BTC-USD, ETH-USD, NVDA, AAPL, and SPY.
- **Monte Carlo Optimization**: Finds the best-performing strategy (Golden Cross or RSI) for current volatility profiles.
- **Strategy Insights**: Highlights the "Best Strategy Right Now" and the "Worst Strategy" based on simulated performance.
- **Detailed Timeline**: Visualizes exactly when "Buy" and "Sell" actions occurred on the price chart.

## Setup Instructions for GitHub Codespaces

1. **Install Dependencies**:
   ```bash
   pip install yfinance pandas numpy streamlit plotly
   ```

2. **Run the Dashboard**:
   ```bash
   streamlit run app.py
   ```

## Usage
- Select an **Asset** from the sidebar.
- Click **Run Global Analysis** to simulate all timeframes.
- View the **Best** and **Worst** strategy recommendations.
- Select a specific timeframe to see the interactive price chart and trade markers.

## Technical Details
The simulator uses 1 year of historical data to calculate daily drift and volatility. It then generates future price paths using GBM. Strategies are optimized by running a grid search across 100 random paths to ensure robustness and avoid look-ahead bias.
