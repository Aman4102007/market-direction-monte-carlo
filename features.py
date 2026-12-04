"""Read daily bars and create features at each session's close."""
import json

import numpy as np
import pandas as pd

BASE = [
    "return_1", "return_5", "close_sma_5", "close_sma_20", "close_sma_50",
    "momentum_10", "volatility_10", "volatility_20", "rsi_14", "macd", "macd_signal",
]


def load_bars(path, close_is_adjusted=False):
    bars = pd.read_csv(path)
    bars.columns = bars.columns.str.strip().str.lower().str.replace(" ", "_")
    if "adj_close" not in bars and close_is_adjusted:
        bars["adj_close"] = bars["close"]
    if not {"date", "adj_close"} <= set(bars):
        raise ValueError(f"{path} needs Date and Adj Close, or an explicitly accepted Close.")
    bars["date"] = pd.to_datetime(bars["date"], format="mixed").dt.normalize()
    if bars["date"].isna().any() or bars["date"].duplicated().any():
        raise ValueError(f"{path} has missing or duplicate session dates.")
    for column in set(bars) & {"adj_close", "open", "high", "low", "close"}:
        bars[column] = pd.to_numeric(bars[column], errors="raise")
        if (~np.isfinite(bars[column]) | (bars[column] <= 0)).any():
            raise ValueError(f"{path} has invalid {column} prices.")
    bars = bars.set_index("date").sort_index()
    sidecar = path.with_suffix(".source.json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text())
        if metadata.get("exclude_gap_samples"):
            bars.attrs["missing_sessions"] = metadata.get("omitted_null_bar_dates", [])
    return bars


def make_features(bars, cross=None):
    close = bars.adj_close
    daily = close.pct_change()
    frame = pd.DataFrame({"return_1": daily, "return_5": close.pct_change(5)})
    for window in (5, 20, 50):
        frame[f"close_sma_{window}"] = close / close.rolling(window).mean() - 1
    frame["momentum_10"] = close.pct_change(10)
    for window in (10, 20):
        frame[f"volatility_{window}"] = daily.rolling(window).std()
    gain = close.diff().clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-close.diff().clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    frame["rsi_14"] = (100 * gain / (gain + loss)).mask((gain + loss) == 0, 50)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    frame["macd"] = macd / close
    frame["macd_signal"] = macd.ewm(span=9, adjust=False).mean() / close
    names = BASE.copy()
    if {"open", "high", "low", "close"} <= set(bars):
        frame["intraday_return"] = bars.close / bars.open - 1
        frame["trading_range"] = (bars.high - bars.low) / bars.open
        names += ["intraday_return", "trading_range"]

    frame["feature_date"] = frame.index
    frame["target_date"] = frame.feature_date.shift(-1)
    frame["feature_close"] = close
    frame["target_close"] = close.shift(-1)
    frame["target_return"] = frame.target_close / close - 1
    frame["actual"] = (frame.target_close > close).astype(int)
    frame["previous_direction"] = (daily > 0).astype(int)
    for missing_date in pd.to_datetime(bars.attrs.get("missing_sessions", [])):
        previous_date = frame.feature_date.shift(1)
        across_gap = (previous_date.lt(missing_date) & frame.feature_date.gt(missing_date)) | (
            frame.feature_date.lt(missing_date) & frame.target_date.gt(missing_date)
        )
        frame.loc[across_gap, "target_date"] = pd.NaT
    frame = frame.reset_index(drop=True)
    for symbol, data in sorted((cross or {}).items()):
        name = f"prior_{symbol}_return"
        source = f"source_{symbol}_date"
        returns = data.adj_close.pct_change().rename(name).rename_axis(source).reset_index()
        frame = pd.merge_asof(
            frame, returns, left_on="feature_date", right_on=source,
            allow_exact_matches=False, tolerance=pd.Timedelta(days=7),
        )
        names.append(name)
    return frame.dropna(subset=names + ["target_date"]).reset_index(drop=True), names

