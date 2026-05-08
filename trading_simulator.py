import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import csv

class TradingSimulator:
    def __init__(self, assets=['BTC-USD', 'ETH-USD', 'NVDA', 'AAPL', 'SPY']):
        self.assets = assets
        self.asset_stats = {}
        self.last_prices = {}
        self.ledger = []
        self.starting_capital_aed = 100
        self.usd_to_aed = 3.6725 # $1 USD = 3.6725 AED (Approx)
        self.starting_capital_usd = self.starting_capital_aed / self.usd_to_aed

    def fetch_data(self):
        print("Fetching historical data...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)

        for asset in self.assets:
            df = yf.download(asset, start=start_date, end=end_date, progress=False)
            if df.empty:
                print(f"Warning: No data found for {asset}")
                continue

            if isinstance(df.columns, pd.MultiIndex):
                close_prices = df['Close'][asset]
            else:
                close_prices = df['Close']

            returns = close_prices.pct_change().dropna()

            self.asset_stats[asset] = {
                'drift': returns.mean(),
                'volatility': returns.std(),
            }
            self.last_prices[asset] = float(close_prices.iloc[-1])
            print(f"Stats for {asset}: Drift={self.asset_stats[asset]['drift']:.6f}, Volatility={self.asset_stats[asset]['volatility']:.6f}")

    def generate_gbm_path(self, asset, days=60):
        stats = self.asset_stats[asset]
        mu = stats['drift']
        sigma = stats['volatility']
        S0 = self.last_prices[asset]

        dt = 1
        prices = [S0]
        for _ in range(days):
            price = prices[-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.normal())
            prices.append(price)
        return pd.Series(prices)

    def strategy_golden_cross(self, prices, short_window, long_window):
        signals = pd.Series(index=prices.index, data=0)
        short_ma = prices.rolling(window=short_window).mean()
        long_ma = prices.rolling(window=long_window).mean()

        for i in range(1, len(prices)):
            if i < long_window:
                continue
            if short_ma.iloc[i] > long_ma.iloc[i] and short_ma.iloc[i-1] <= long_ma.iloc[i-1]:
                signals.iloc[i] = 1 # Buy
            elif short_ma.iloc[i] < long_ma.iloc[i] and short_ma.iloc[i-1] >= long_ma.iloc[i-1]:
                signals.iloc[i] = -1 # Sell
        return signals

    def strategy_rsi(self, prices, period, buy_threshold, sell_threshold):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        # Avoid division by zero
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(50) # Neutral RSI if no movement

        signals = pd.Series(index=prices.index, data=0)
        for i in range(1, len(prices)):
            if i < period:
                continue
            if rsi.iloc[i] < buy_threshold:
                signals.iloc[i] = 1
            elif rsi.iloc[i] > sell_threshold:
                signals.iloc[i] = -1
        return signals

    def backtest(self, prices, signals, asset_name, strategy_name, record_ledger=False):
        cash = self.starting_capital_usd
        holdings = 0
        history = []

        for i in range(len(prices)):
            price = prices.iloc[i]
            signal = signals.iloc[i]
            action = "Hold"

            if signal == 1 and cash > 0:
                # Buy all-in
                holdings += cash / price
                cash = 0
                action = "Buy"
            elif signal == -1 and holdings > 0:
                # Sell all
                cash += holdings * price
                holdings = 0
                action = "Sell"

            total_value = cash + (holdings * price)
            if record_ledger:
                self.ledger.append({
                    'Asset': asset_name,
                    'Strategy': strategy_name,
                    'Day': i,
                    'Action': action,
                    'Price': f"{price:.2f}",
                    'Cash': f"{cash:.2f}",
                    'Holdings': f"{holdings:.6f}",
                    'Total Value USD': f"{total_value:.2f}",
                    'Total Value AED': f"{total_value * self.usd_to_aed:.2f}"
                })

        return cash + (holdings * prices.iloc[-1])

    def optimize_strategy(self, asset, simulations=100):
        print(f"Optimizing strategy for {asset}...")
        results = []

        # Define parameter grid
        gc_params = [(7, 30), (5, 20), (10, 50)]
        rsi_params = [(14, 30, 70), (10, 20, 80), (14, 40, 60)]

        # Generate 100 paths for optimization
        paths = [self.generate_gbm_path(asset) for _ in range(simulations)]

        best_avg_return = -1
        best_strategy = None

        # Test Golden Cross
        for sw, lw in gc_params:
            returns = []
            for path in paths:
                signals = self.strategy_golden_cross(path, sw, lw)
                final_val = self.backtest(path, signals, asset, f"GC_{sw}_{lw}")
                returns.append(final_val)
            avg_return = np.mean(returns)
            results.append({'type': 'GC', 'params': (sw, lw), 'avg_return': avg_return})
            if avg_return > best_avg_return:
                best_avg_return = avg_return
                best_strategy = ('GC', (sw, lw))

        # Test RSI
        for p, bt, st in rsi_params:
            returns = []
            for path in paths:
                signals = self.strategy_rsi(path, p, bt, st)
                final_val = self.backtest(path, signals, asset, f"RSI_{p}_{bt}_{st}")
                returns.append(final_val)
            avg_return = np.mean(returns)
            results.append({'type': 'RSI', 'params': (p, bt, st), 'avg_return': avg_return})
            if avg_return > best_avg_return:
                best_avg_return = avg_return
                best_strategy = ('RSI', (p, bt, st))

        return best_strategy

    def run_simulation(self):
        self.fetch_data()
        self.ledger = []

        total_initial_aed = len(self.assets) * self.starting_capital_aed
        total_final_val_gc = 0
        total_final_val_opt = 0

        summary = []

        for asset in self.assets:
            # 1. Optimize on 100 random paths
            best_strat_type, best_params = self.optimize_strategy(asset)

            # 2. Final evaluation path
            eval_path = self.generate_gbm_path(asset)

            # Baseline Golden Cross (7, 30)
            gc_signals = self.strategy_golden_cross(eval_path, 7, 30)
            final_val_gc = self.backtest(eval_path, gc_signals, asset, "Baseline_GC_7_30")

            # Optimized Strategy
            if best_strat_type == 'GC':
                opt_signals = self.strategy_golden_cross(eval_path, *best_params)
                strat_name = f"Optimized_GC_{best_params[0]}_{best_params[1]}"
            else:
                opt_signals = self.strategy_rsi(eval_path, *best_params)
                strat_name = f"Optimized_RSI_{best_params[0]}_{best_params[1]}_{best_params[2]}"

            final_val_opt = self.backtest(eval_path, opt_signals, asset, strat_name, record_ledger=True)

            total_final_val_gc += final_val_gc * self.usd_to_aed
            total_final_val_opt += final_val_opt * self.usd_to_aed

            summary.append({
                'Asset': asset,
                'Baseline GC (AED)': final_val_gc * self.usd_to_aed,
                'Optimized (AED)': final_val_opt * self.usd_to_aed,
                'Best Strategy': strat_name
            })

        # Write ledger
        with open('daily_ledger.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.ledger[0].keys())
            writer.writeheader()
            writer.writerows(self.ledger)

        # Print Summary
        print("\n" + "="*50)
        print("TRADING SIMULATOR PERFORMANCE SUMMARY")
        print("="*50)
        for s in summary:
            print(f"Asset: {s['Asset']}")
            print(f"  - Baseline GC (7/30) Final: {s['Baseline GC (AED)']:.2f} AED")
            print(f"  - Optimized Strategy Final: {s['Optimized (AED)']:.2f} AED")
            print(f"  - Strategy Selected: {s['Best Strategy']}")
            print("-" * 30)

        total_return_gc = ((total_final_val_gc - total_initial_aed) / total_initial_aed) * 100
        total_return_opt = ((total_final_val_opt - total_initial_aed) / total_initial_aed) * 100

        print(f"Total Portfolio Initial Value: {total_initial_aed:.2f} AED")
        print(f"Total Portfolio Final Value (Baseline GC): {total_final_val_gc:.2f} AED ({total_return_gc:+.2f}%)")
        print(f"Total Portfolio Final Value (Optimized): {total_final_val_opt:.2f} AED ({total_return_opt:+.2f}%)")
        print("="*50)

if __name__ == "__main__":
    sim = TradingSimulator()
    sim.run_simulation()
