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
        self.usd_to_aed = 3.6725
        self.starting_capital_aed = 100
        self.starting_capital_usd = self.starting_capital_aed / self.usd_to_aed

    def fetch_data(self):
        print("Fetching historical data...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)

        for asset in self.assets:
            try:
                df = yf.download(asset, start=start_date, end=end_date, progress=False)
                if df.empty:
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
            except Exception as e:
                print(f"Error fetching {asset}: {e}")

    def generate_gbm_path(self, asset, days=60):
        stats = self.asset_stats.get(asset)
        if not stats: return pd.Series()
        mu = stats['drift']
        sigma = stats['volatility']
        S0 = self.last_prices[asset]

        prices = [S0]
        for _ in range(days):
            price = prices[-1] * np.exp((mu - 0.5 * sigma**2) + sigma * np.random.normal())
            prices.append(price)
        return pd.Series(prices)

    def strategy_golden_cross(self, prices, short_window, long_window):
        signals = pd.Series(index=prices.index, data=0)
        if len(prices) <= long_window: return signals
        short_ma = prices.rolling(window=short_window).mean()
        long_ma = prices.rolling(window=long_window).mean()

        for i in range(1, len(prices)):
            if i < long_window: continue
            if short_ma.iloc[i] > long_ma.iloc[i] and short_ma.iloc[i-1] <= long_ma.iloc[i-1]:
                signals.iloc[i] = 1
            elif short_ma.iloc[i] < long_ma.iloc[i] and short_ma.iloc[i-1] >= long_ma.iloc[i-1]:
                signals.iloc[i] = -1
        return signals

    def strategy_rsi(self, prices, period, buy_threshold, sell_threshold):
        signals = pd.Series(index=prices.index, data=0)
        if len(prices) <= period: return signals
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(50)

        for i in range(1, len(prices)):
            if i < period: continue
            if rsi.iloc[i] < buy_threshold:
                signals.iloc[i] = 1
            elif rsi.iloc[i] > sell_threshold:
                signals.iloc[i] = -1
        return signals

    def backtest(self, prices, signals):
        cash = self.starting_capital_usd
        holdings = 0
        history = []

        for i in range(len(prices)):
            price = prices.iloc[i]
            signal = signals.iloc[i]
            action = "Hold"

            if signal == 1 and cash > 0:
                holdings += cash / price
                cash = 0
                action = "Buy"
            elif signal == -1 and holdings > 0:
                cash += holdings * price
                holdings = 0
                action = "Sell"

            total_val = cash + (holdings * price)
            history.append({
                'Day': i,
                'Price': price,
                'Action': action,
                'Cash': cash,
                'Holdings': holdings,
                'Total_Value_USD': total_val,
                'Total_Value_AED': total_val * self.usd_to_aed
            })

        return pd.DataFrame(history)

    def get_best_strategy(self, asset, days=60):
        gc_params = [(7, 30), (5, 20), (10, 50)]
        rsi_params = [(14, 30, 70), (10, 20, 80), (14, 40, 60)]

        best_strat = None
        max_avg_val = -1

        paths = [self.generate_gbm_path(asset, days) for _ in range(100)]

        for sw, lw in gc_params:
            vals = []
            for p in paths:
                sig = self.strategy_golden_cross(p, sw, lw)
                res = self.backtest(p, sig)
                vals.append(res['Total_Value_USD'].iloc[-1])
            avg = np.mean(vals)
            if avg > max_avg_val:
                max_avg_val = avg
                best_strat = ('GC', (sw, lw))

        for p_rsi, bt, st in rsi_params:
            vals = []
            for p in paths:
                sig = self.strategy_rsi(p, p_rsi, bt, st)
                res = self.backtest(p, sig)
                vals.append(res['Total_Value_USD'].iloc[-1])
            avg = np.mean(vals)
            if avg > max_avg_val:
                max_avg_val = avg
                best_strat = ('RSI', (p_rsi, bt, st))

        return best_strat

    def run_cli_simulation(self):
        self.fetch_data()
        all_optimized_history = []

        total_initial_aed = len(self.assets) * self.starting_capital_aed
        total_final_val_gc = 0
        total_final_val_opt = 0

        print("\n" + "="*50)
        print("TRADING SIMULATOR PERFORMANCE SUMMARY (60-DAY)")
        print("="*50)

        for asset in self.assets:
            best_type, best_params = self.get_best_strategy(asset, 60)
            eval_path = self.generate_gbm_path(asset, 60)

            # Baseline GC
            gc_sig = self.strategy_golden_cross(eval_path, 7, 30)
            gc_res = self.backtest(eval_path, gc_sig)
            final_val_gc = gc_res['Total_Value_AED'].iloc[-1]

            # Optimized
            if best_type == 'GC':
                opt_sig = self.strategy_golden_cross(eval_path, *best_params)
                strat_name = f"GC {best_params}"
            else:
                opt_sig = self.strategy_rsi(eval_path, *best_params)
                strat_name = f"RSI {best_params}"

            opt_res = self.backtest(eval_path, opt_sig)
            final_val_opt = opt_res['Total_Value_AED'].iloc[-1]

            # Record for ledger
            opt_res['Asset'] = asset
            opt_res['Strategy'] = f"Optimized_{strat_name}"
            all_optimized_history.append(opt_res)

            total_final_val_gc += final_val_gc
            total_final_val_opt += final_val_opt

            print(f"Asset: {asset}")
            print(f"  - Baseline GC (7/30) Final: {final_val_gc:.2f} AED")
            print(f"  - Optimized ({strat_name}) Final: {final_val_opt:.2f} AED")
            print("-" * 30)

        # Save Ledger
        full_ledger = pd.concat(all_optimized_history)
        # Reorder columns as requested: Action, Price, Cash, Holdings, Total Value
        full_ledger = full_ledger[['Asset', 'Strategy', 'Day', 'Action', 'Price', 'Cash', 'Holdings', 'Total_Value_USD', 'Total_Value_AED']]
        full_ledger.to_csv('daily_ledger.csv', index=False)
        print(f"Daily ledger saved to daily_ledger.csv")

        total_return_gc = ((total_final_val_gc - total_initial_aed) / total_initial_aed) * 100
        total_return_opt = ((total_final_val_opt - total_initial_aed) / total_initial_aed) * 100

        print(f"\nTotal Portfolio Initial Value: {total_initial_aed:.2f} AED")
        print(f"Total Portfolio Final Value (Baseline GC): {total_final_val_gc:.2f} AED ({total_return_gc:+.2f}%)")
        print(f"Total Portfolio Final Value (Optimized): {total_final_val_opt:.2f} AED ({total_return_opt:+.2f}%)")
        print("="*50)

if __name__ == "__main__":
    sim = TradingSimulator()
    sim.run_cli_simulation()
