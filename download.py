"""Cache Yahoo Finance chart responses and export normalized daily CSV files."""
import argparse
from datetime import date, datetime, time, timezone
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from curl_cffi import requests

SYMBOLS = ("SPY", "^NSEBANK", "QQQ", "IWM", "TLT", "GLD", "USO", "UUP", "^VIX")


def endpoint(symbol, start, end):
    def epoch(day):
        return int(datetime.combine(date.fromisoformat(day), time(), timezone.utc).timestamp())
    return (f"https://query2.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}"
            f"?period1={epoch(start)}&period2={epoch(end)}&interval=1d")


def export(symbol, directory, start, end):
    default_window = (start, end) == ("2010-01-01", "2026-11-01")
    raw = directory / (f"{symbol}.json" if default_window else f"{symbol}_{start}_{end}.json")
    url = endpoint(symbol, start, end)
    if not raw.exists():
        response = requests.get(url, impersonate="chrome", timeout=30)
        response.raise_for_status()
        payload = response.json()
        if not payload["chart"]["result"]:
            raise ValueError(f"No chart results for {symbol}")
        raw.write_bytes(response.content)
    result = json.loads(raw.read_bytes())["chart"]["result"][0]
    meta = result["meta"]
    if meta["symbol"] != symbol:
        raise ValueError(f"Cached symbol does not match {symbol}")
    quotes = result["indicators"]["quote"][0]
    adjusted = result["indicators"].get("adjclose")
    is_index = meta.get("instrumentType") == "INDEX" or symbol in {"^NSEBANK", "^VIX"}
    if not adjusted and not is_index:
        raise ValueError(f"Missing adjusted close for {symbol}")
    dates = (pd.to_datetime(result["timestamp"], unit="s", utc=True)
             .tz_convert(meta["exchangeTimezoneName"]).strftime("%Y-%m-%d"))
    frame = pd.DataFrame(quotes).assign(
        date=dates, adj_close=adjusted[0]["adjclose"] if adjusted else quotes["close"]
    )
    frame = frame.loc[(frame.date >= start) & (frame.date < end)]
    essential = ["adj_close", "open", "high", "low", "close"]
    missing = frame[essential].isna().any(axis=1)
    omitted_dates = frame.loc[missing, "date"].tolist()
    frame = frame.loc[~missing]
    if frame.empty:
        raise ValueError(f"{symbol} has no valid bars in the requested range.")
    csv_path = directory / f"{symbol}.csv"
    frame.to_csv(csv_path, index=False)
    csv_path.with_suffix(".source.json").write_text(json.dumps({
        "provider": "Yahoo Finance chart API",
        "url": url,
        "ticker": symbol,
        "exchange_timezone": meta["exchangeTimezoneName"],
        "instrument_type": meta.get("instrumentType"),
        "currency": meta.get("currency"),
        "requested_start": start,
        "requested_end_exclusive": end,
        "price_adjustment": "Yahoo Adj Close; Yahoo OHLC as delivered" if adjusted else
        "Published index close (no distribution adjustment); Yahoo OHLC as delivered",
        "raw_file": raw.as_posix(),
        "omitted_null_bar_dates": omitted_dates,
        "exclude_gap_samples": bool(omitted_dates) and symbol != "^VIX",
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-11-01")
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for symbol in args.symbols:
        export(symbol, args.directory, args.start, args.end)


if __name__ == "__main__":
    main()

