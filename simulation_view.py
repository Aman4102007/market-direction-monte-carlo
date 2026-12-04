"""Streamlit controls and charts for the separate Monte Carlo experiment."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from monte_carlo import TRADING_DAYS, historical_coverage, simulate

COLORS = ["#64e1cb", "#9086ff"]


def show(chart, prices):
    st.subheader("Monte Carlo price simulation")
    st.caption("Geometric Brownian motion projects a distribution of adjusted prices from historical daily returns.")
    windows = (126, 252, 504) if len(prices) >= 252 else (21, 42, 63)
    lookbacks = [window for window in windows if len(prices) >= window + 22]
    if not lookbacks:
        st.info("At least 43 shared daily closes are needed for this simulation.")
        return

    controls = st.columns(3)
    lookback = controls[1].selectbox("Calibration sessions", lookbacks,
                                    index=lookbacks.index(252 if 252 in lookbacks else 42)
                                    if 252 in lookbacks or 42 in lookbacks else 0)
    max_horizon = min(120, len(prices) - lookback - 10)
    horizon = controls[0].slider("Shared sessions ahead", 1, max_horizon, min(30, max_horizon))
    paths = controls[2].selectbox("Simulated paths", [1000, 5000, 10000], index=1)
    simulated, returns = simulate(prices, lookback, horizon, paths, seed=42)
    large_moves = np.expm1(returns).abs().max()
    if (large_moves >= .4).any():
        moves = ", ".join(f"{ticker} {value:.1%}" for ticker, value in large_moves.items() if value >= .4)
        st.warning(f"The calibration window contains large one-step moves ({moves}, absolute return). "
                   "These can strongly influence the simulation.")
    terminal = simulated[:, -1, :] / prices.iloc[-1].to_numpy() - 1
    quantiles = np.quantile(simulated, [.05, .5, .95], axis=0)
    loss = -terminal
    var = np.quantile(loss, .95, axis=0)
    es = [loss[loss[:, i] >= var[i], i].mean() for i in range(2)]
    coverage, origins = historical_coverage(prices, lookback, horizon)

    st.caption(f"Starting closes on {prices.index[-1]:%Y-%m-%d} in each instrument's native units · "
               f"Calibration {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d} · "
               f"Daily return correlation {returns.corr().iloc[0, 1]:.2f} · Seed 42")
    table = pd.DataFrame({
        "Stock": prices.columns,
        "Starting level": prices.iloc[-1].to_numpy(),
        "Median ending level": quantiles[1, -1],
        "Annualized volatility (%)": returns.std().to_numpy() * np.sqrt(TRADING_DAYS) * 100,
        "Median return (%)": np.median(terminal, axis=0) * 100,
        "Chance of ending below start (%)": (terminal < 0).mean(axis=0) * 100,
        "95% VaR loss (%)": var * 100,
        "95% expected shortfall loss (%)": np.asarray(es) * 100,
        "Historical 90% interval coverage (%)": coverage.to_numpy() * 100,
    })
    st.dataframe(table.round(2), hide_index=True)
    st.caption("A negative VaR means the model's 95th-percentile loss is a gain. "
               "Expected shortfall averages losses at or beyond the VaR threshold. "
               "Compare percentage returns across currencies and index points.")

    st.subheader("Simulated price paths")
    for column, i in zip(st.columns(2), range(2)):
        with column:
            fig = go.Figure()
            days = list(range(horizon + 1))
            for path in simulated[:18, :, i]:
                fig.add_scatter(x=days, y=path, mode="lines", line=dict(color=COLORS[i], width=1),
                                opacity=.22, showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=days, y=quantiles[0, :, i], mode="lines", name="5th percentile",
                            line=dict(color="#8694a8", dash="dot"))
            fig.add_scatter(x=days, y=quantiles[2, :, i], mode="lines", name="95th percentile",
                            fill="tonexty", fillcolor="rgba(134,148,168,0.12)",
                            line=dict(color="#8694a8", dash="dot"))
            fig.add_scatter(x=days, y=quantiles[1, :, i], mode="lines", name="Median",
                            line=dict(color=COLORS[i], width=3))
            fig.update_layout(title=prices.columns[i], xaxis_title="Trading sessions ahead",
                              yaxis_title="Adjusted close (native units)")
            chart(fig)

    columns = st.columns(2)
    with columns[0]:
        st.subheader("Ending return distributions")
        series = pd.DataFrame(terminal * 100, columns=prices.columns).melt(
            var_name="Stock", value_name="Ending return (%)"
        )
        fig = px.histogram(series, x="Ending return (%)", color="Stock", barmode="overlay",
                           histnorm="probability density", opacity=.6, color_discrete_sequence=COLORS)
        fig.add_vline(x=0, line_dash="dot", line_color="#e6edf6")
        chart(fig)
    with columns[1]:
        st.subheader("Recent historical performance")
        history = prices.tail(lookback + 1)
        indexed = history.div(history.iloc[0]).mul(100)
        chart(px.line(indexed, labels={"value": "Indexed adjusted price (start = 100)", "date": "Session"},
                      color_discrete_sequence=COLORS))
    st.caption(f"Historical coverage uses {len(origins)} rolling origins from {origins[0]:%Y-%m-%d} to "
               f"{origins[-1]:%Y-%m-%d}. Each interval was fitted on earlier returns through its origin. "
               "Origins overlap, so coverage is descriptive. The model assumes constant drift and volatility, "
               "correlated Gaussian shocks per shared session, and no explicit news or jumps. "
               "Shared sessions use matching local market dates. Exchange closes can occur at different times, "
               "and a step can span a market-specific holiday.")

