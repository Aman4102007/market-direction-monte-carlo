"""Two-stock geometric Brownian motion simulation and rolling coverage check."""
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.special import ndtr

TRADING_DAYS = 252


def next_up_probability(close, lookback):
    """Compute the one-session GBM sign probability using trailing estimates."""
    window = np.log(close).diff().rolling(lookback)
    mean, scale = window.mean(), window.std()
    probability = pd.Series(ndtr(mean / scale), index=close.index)
    return probability.mask(scale.eq(0), mean.gt(0).astype(float))


def simulate(prices, lookback, horizon, paths, seed):
    """Use aligned daily log returns and correlated shocks for both stocks."""
    returns = np.log(prices).diff().dropna().tail(lookback)
    if len(returns) != lookback:
        raise ValueError("Insufficient shared price history for the selected lookback.")
    # Keep each stock's draws fixed when the dashboard swaps the display order.
    ordered = returns.sort_index(axis=1)
    rng = np.random.default_rng(seed)
    shocks = rng.multivariate_normal(ordered.mean().to_numpy(), ordered.cov().to_numpy(),
                                     size=(paths, horizon))
    shocks = shocks[:, :, ordered.columns.get_indexer(prices.columns)]
    log_paths = np.concatenate([np.zeros((paths, 1, 2)), shocks.cumsum(axis=1)], axis=1)
    return np.exp(log_paths) * prices.iloc[-1].to_numpy(), returns


def historical_coverage(prices, lookback, horizon, max_origins=252):
    """Evaluate the analytic GBM 90% interval from trailing-only estimates."""
    log_prices = np.log(prices)
    returns = log_prices.diff()
    mu = returns.rolling(lookback).mean()
    sigma = returns.rolling(lookback).std()
    realized = log_prices.shift(-horizon) - log_prices
    valid = mu.notna().all(axis=1) & realized.notna().all(axis=1)
    distance = (realized - mu * horizon).abs()
    inside = distance.le(NormalDist().inv_cdf(.95) * sigma * np.sqrt(horizon))
    checked = inside.loc[valid].tail(max_origins)
    return checked.mean(), checked.index

