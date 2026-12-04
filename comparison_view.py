"""Run direction benchmarking and Monte Carlo under one user-selected comparison."""
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from curl_cffi.requests.exceptions import RequestException
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve
import streamlit as st

from download import export
from experiment import run
from features import load_bars
from simulation_view import show as show_simulation


START = "2010-01-01"
SNAPSHOT = date(2026, 10, 30)
FILES = ("metrics.csv", "predictions.csv", "validation.csv", "run_config.json")
SYMBOL = re.compile(r"\^?[A-Z0-9][A-Z0-9.=^_-]{0,19}")


def acquire(root, temporary, ticker, end, upload, accepted_close):
    if upload:
        data = upload.getvalue()
        path = temporary / f"{ticker}.csv"
        path.write_bytes(data)
        path.with_suffix(".source.json").write_text(json.dumps({
            "provider": "Uploaded daily CSV",
            "filename": upload.name,
            "ticker": ticker,
            "price_adjustment": "Supplied Adj Close or explicitly accepted Close" if accepted_close
            else "Supplied Adj Close",
        }), encoding="utf-8")
        return path
    if end == SNAPSHOT:
        cached = root / "data" / f"{ticker}.csv"
        if cached.exists() and cached.with_suffix(".source.json").exists():
            return cached
    until = (end + timedelta(days=1)).isoformat()
    key = sha256(f"{ticker}|{START}|{until}".encode()).hexdigest()[:20]
    cache = root / "data" / "custom" / key
    cache.mkdir(parents=True, exist_ok=True)
    export(ticker, cache, START, until)
    return cache / f"{ticker}.csv"


def compare(root, tickers, end, inputs, status):
    research, bars = {}, {}
    with TemporaryDirectory(prefix="market-comparison-") as directory:
        temporary = Path(directory)
        for ticker, (upload, accepted_close) in zip(tickers, inputs):
            status.write(f"Loading {ticker} daily prices")
            try:
                path = acquire(root, temporary, ticker, end, upload, accepted_close)
                bars[ticker] = load_bars(path, accepted_close)
            except (RequestException, OSError, ValueError, KeyError, IndexError) as error:
                raise ValueError(f"{ticker}: {error}. Check the symbol or supply a daily CSV.") from error
            if len(bars[ticker]) < 180:
                raise ValueError(f"{ticker} has fewer than 180 valid daily observations.")
            status.write(f"Training and evaluating three direction models for {ticker}")
            output = temporary / f"results_{ticker}"
            try:
                run(ticker, path, output, close_is_adjusted=accepted_close, gbm_lookback=63)
            except ValueError as error:
                raise ValueError(f"{ticker}: the data could not support the direction run. {error}") from error
            files = {name: (output / name).read_bytes() for name in FILES}
            research[ticker] = files
    shared = pd.concat({ticker: frame.adj_close for ticker, frame in bars.items()}, axis=1, join="inner")
    return research, shared


def read(files, name, **kwargs):
    return pd.read_csv(BytesIO(files[name]), **kwargs)


def direction(chart, runs):
    st.subheader("ML next-session direction")
    st.caption("Each instrument trains on its own market calendar and has its own untouched chronological holdout. "
               "GBM next-up estimates the one-session probability analytically from 63 trailing log returns. "
               "It uses the same test dates and 0.5 decision threshold as the ML models.")
    scores = pd.concat([
        read(files, "metrics.csv").assign(Instrument=ticker) for ticker, files in runs.items()
    ], ignore_index=True)
    always = scores.loc[scores.model.eq("Always up")].set_index("Instrument").accuracy
    gbm = scores.loc[scores.model.eq("GBM next-up")].set_index("Instrument").accuracy
    scores["Δ always up (pp)"] = (scores.accuracy - scores.Instrument.map(always)) * 100
    scores["Δ GBM (pp)"] = (scores.accuracy - scores.Instrument.map(gbm)) * 100
    names = {"accuracy": "Accuracy (%)", "balanced_accuracy": "Balanced accuracy (%)",
             "up_f1": "Up F1 (%)", "down_flat_recall": "Down/flat recall (%)"}
    for column in names:
        scores[column] *= 100
    scores = scores.rename(columns=names)
    st.dataframe(scores[["Instrument", "model", *names.values(), "roc_auc", "Δ always up (pp)", "Δ GBM (pp)"]]
                 .round(3), hide_index=True)
    chart(px.bar(scores, x="model", y="Accuracy (%)", color="Instrument", barmode="group"))
    instrument = st.selectbox("Inspect instrument", list(runs))
    files = runs[instrument]
    pred = read(files, "predictions.csv", parse_dates=["feature_date", "target_date"])
    local = scores.loc[scores.Instrument.eq(instrument)].set_index("model")
    model = st.selectbox("Inspect model", local.index.tolist(), index=2)
    row = local.loc[model]
    matrix, curve = st.columns(2)
    with matrix:
        st.subheader("Confusion matrix")
        chart(px.imshow([[row.tn, row.fp], [row.fn, row.tp]], text_auto=True,
                        x=["Down/flat", "Up"], y=["Down/flat", "Up"], color_continuous_scale="Teal",
                        labels={"x": "Predicted", "y": "Actual", "color": "Sessions"}))
    with curve:
        st.subheader("ROC curves")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                        line=dict(dash="dot", color="#8694a8"))
        for fitted, group in pred.groupby("model", sort=False):
            auc = local.loc[fitted, "roc_auc"]
            if pd.notna(auc):
                fpr, tpr, _ = roc_curve(group.actual, group.probability_up)
                fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{fitted} ({auc:.3f})")
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        chart(fig)

    selected = pred.loc[pred.model.eq(model)]
    errors = selected.loc[selected.actual.ne(selected.prediction)].copy()
    errors["Realized return (%)"] = errors.target_return * 100
    with st.expander(f"Test-date errors ({len(errors)})"):
        st.dataframe(errors[["feature_date", "target_date", "actual", "prediction", "probability_up",
                             "Realized return (%)"]], hide_index=True)
    with st.expander("Validation and downloads"):
        validation = read(files, "validation.csv")
        st.dataframe(validation.pivot(index="model", columns="fold", values="accuracy").mul(100).round(2))
        for column, name in zip(st.columns(4), FILES):
            column.download_button(name, files[name], file_name=f"{instrument}_{name}", on_click="ignore")


def show(chart, root):
    st.subheader("Compare two instruments")
    st.caption("Enter any two Yahoo Finance tickers or label and upload two local CSVs. "
               "Exchange suffixes matter for foreign listings. Both inputs start blank.")
    with st.form("instrument-comparison"):
        choices = []
        for column, letter in zip(st.columns(2), "AB"):
            with column:
                ticker = st.text_input(f"Instrument {letter} ticker", placeholder="e.g. RELIANCE.NS or ^NSEI"
                                       if letter == "A" else "e.g. MSFT or ^GSPC")
                upload = st.file_uploader(f"Instrument {letter} CSV (optional)", type="csv")
                use_close = st.checkbox(f"Accept {letter} CSV Close as adjusted")
                choices.append((ticker.strip().upper(), upload, use_close))
        end = st.date_input("Yahoo history through", value=SNAPSHOT, min_value=date(2011, 1, 1),
                            max_value=max(SNAPSHOT, date.today() - timedelta(days=1)),
                            help="Inclusive date for Yahoo Finance requests. Uploaded CSVs use their full range.")
        submitted = st.form_submit_button("Run both methods", type="primary")
    if submitted:
        tickers = [ticker for ticker, _, _ in choices]
        if len(set(tickers)) != 2 or not all(SYMBOL.fullmatch(ticker) for ticker in tickers):
            st.error("Enter two distinct valid tickers. Use letters, digits and Yahoo ticker punctuation.")
        else:
            with st.status("Running the selected comparison", expanded=True) as status:
                try:
                    new_result = compare(root, tickers, end, [(file, flag) for _, file, flag in choices], status)
                except ValueError as error:
                    status.update(label="Comparison failed", state="error")
                    st.error(str(error))
                else:
                    st.session_state["selected_comparison"] = new_result
                    status.update(label="Comparison complete", state="complete", expanded=False)

    saved = st.query_params.get("comparison")
    if "selected_comparison" not in st.session_state and saved and re.fullmatch(r"[a-z0-9-]+", saved):
        directory = root / "results" / "comparisons" / saved
        if (directory / "instruments.json").is_file():
            tickers = json.loads((directory / "instruments.json").read_text())
            if len(tickers) == 2 and all(SYMBOL.fullmatch(ticker) for ticker in tickers):
                runs = {ticker: {name: (directory / ticker / name).read_bytes() for name in FILES}
                        for ticker in tickers}
                shared = pd.read_csv(directory / "shared_closes.csv", index_col=0, parse_dates=True)
                st.session_state["selected_comparison"] = runs, shared
    if "selected_comparison" not in st.session_state:
        st.info("Choose two instruments and run the comparison. Yahoo data requires network access for "
                "uncached symbols. CSVs need Date and Adj Close, with OHLC optional.")
        return
    runs, shared = st.session_state["selected_comparison"]
    st.header(" vs ".join(runs))
    coverage = []
    for ticker, files in runs.items():
        config = json.loads(files["run_config.json"])
        source = config["sources"][0]
        coverage.append({
            "Instrument": ticker, "Source": source["provider"], "Currency / unit": source.get("currency") or "Native units",
            "History start": source["first_session"], "History end": source["last_session"],
            "First test target": config["test_first_target"][:10],
            "Last test target": config["test_last_target"][:10], "Test sessions": config["test_rows"],
        })
    st.dataframe(coverage, hide_index=True)
    if min(row["Test sessions"] for row in coverage) < 30:
        st.warning("This comparison has fewer than 30 holdout sessions per instrument. "
                   "A single prediction can materially change the ranking.")
    if all(json.loads(files["run_config.json"])["sources"][0].get("alignment") for files in runs.values()):
        st.caption("This saved comparison uses only dates present in both source histories.")
    st.caption("ML is evaluated on realized next-session signs. Monte Carlo projects possible prices and "
               "reports historical interval coverage. Compare both using the data and metrics appropriate to each output.")
    modes = ["ML direction models", "Monte Carlo simulation"]
    default = modes[1] if st.query_params.get("view") == "simulation" else modes[0]
    ml, simulation = st.tabs(modes, default=default)
    with ml:
        direction(chart, runs)
    with simulation:
        show_simulation(chart, shared)

