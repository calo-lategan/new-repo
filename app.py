import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from trading_simulator import TradingSimulator

st.set_page_config(page_title="Asset Trading Simulator", layout="wide")

st.title("📈 Bitcoin & Diverse Asset Trading Simulator")
st.markdown("Real-world data driven simulation using Geometric Brownian Motion and Strategy Optimization.")

if 'sim' not in st.session_state:
    with st.spinner("Fetching market data..."):
        sim = TradingSimulator()
        sim.fetch_data()
        st.session_state.sim = sim

sim = st.session_state.sim

st.sidebar.header("Parameters")
asset = st.sidebar.selectbox("Select Asset", sim.assets)
timeframes = ["1 Day", "1 Week", "1 Month", "3 Months", "6 Months", "1 Year"]

tf_map = {
    "1 Day": 1,
    "1 Week": 7,
    "1 Month": 30,
    "3 Months": 90,
    "6 Months": 180,
    "1 Year": 365
}

if st.sidebar.button("Run Global Analysis"):
    all_results = []

    progress_bar = st.progress(0)
    for i, tf in enumerate(timeframes):
        days = tf_map[tf]
        with st.spinner(f"Analyzing {tf}..."):
            # Find best on random paths
            best_type, best_params = sim.get_best_strategy(asset, days)

            # Eval on a fresh path
            eval_path = sim.generate_gbm_path(asset, days)

            # Baseline
            gc_sig = sim.strategy_golden_cross(eval_path, 7, 30)
            gc_res = sim.backtest(eval_path, gc_sig)

            # Optimized
            if best_type == 'GC':
                opt_sig = sim.strategy_golden_cross(eval_path, *best_params)
                strat_name = f"GC {best_params}"
            else:
                opt_sig = sim.strategy_rsi(eval_path, *best_params)
                strat_name = f"RSI {best_params}"

            opt_res = sim.backtest(eval_path, opt_sig)

            initial = opt_res['Total_Value_AED'].iloc[0]
            final = opt_res['Total_Value_AED'].iloc[-1]
            ret_pct = ((final - initial) / initial) * 100

            all_results.append({
                'Timeframe': tf,
                'Days': days,
                'Best_Strategy': strat_name,
                'Return_%': ret_pct,
                'Final_Value': final,
                'History': opt_res,
                'Price_Path': eval_path
            })
        progress_bar.progress((i + 1) / len(timeframes))

    st.session_state.results = all_results

if 'results' in st.session_state:
    results = st.session_state.results

    # Recommendation logic
    df_res = pd.DataFrame(results)
    best_overall = df_res.sort_values('Return_%', ascending=False).iloc[0]
    worst_overall = df_res.sort_values('Return_%', ascending=True).iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.success(f"### 🏆 Best Strategy: {best_overall['Best_Strategy']}")
        st.write(f"Highest return of **{best_overall['Return_%']:.2f}%** found in the **{best_overall['Timeframe']}** simulation.")
    with c2:
        st.error(f"### 📉 Worst Period: {worst_overall['Timeframe']}")
        st.write(f"Lowest return of **{worst_overall['Return_%']:.2f}%** using **{worst_overall['Best_Strategy']}**.")

    st.divider()

    # Timeframe selection for detail
    selected_tf = st.selectbox("Select Timeframe to View Detail", timeframes, index=2)
    detail = next(item for item in results if item["Timeframe"] == selected_tf)

    # Plotting
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                       vertical_spacing=0.1, subplot_titles=(f"{asset} Price Path ({selected_tf})", "Portfolio Value (AED)"),
                       row_heights=[0.7, 0.3])

    res_df = detail['History']
    fig.add_trace(go.Scatter(x=res_df['Day'], y=res_df['Price'], name="Price", line=dict(color='gray')), row=1, col=1)

    buys = res_df[res_df['Action'] == 'Buy']
    sells = res_df[res_df['Action'] == 'Sell']

    fig.add_trace(go.Scatter(x=buys['Day'], y=buys['Price'], mode='markers', name='Buy',
                            marker=dict(color='green', size=12, symbol='triangle-up')), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells['Day'], y=sells['Price'], mode='markers', name='Sell',
                            marker=dict(color='red', size=12, symbol='triangle-down')), row=1, col=1)

    fig.add_trace(go.Scatter(x=res_df['Day'], y=res_df['Total_Value_AED'], name="Portfolio Value", line=dict(color='cyan')), row=2, col=1)

    fig.update_layout(height=600, template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Investment Timeline")
    trades = res_df[res_df['Action'] != 'Hold']
    if not trades.empty:
        st.table(trades[['Day', 'Action', 'Price', 'Total_Value_AED']])
    else:
        st.info("No trades executed during this period with the selected strategy.")
else:
    st.info("Click 'Run Global Analysis' in the sidebar to test strategies across all timeframes.")
