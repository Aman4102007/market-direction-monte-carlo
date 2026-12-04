"""Local dashboard for saved research holdouts."""
import json
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve
import streamlit as st

from comparison_view import show as show_comparison

ROOT = Path(__file__).parent
MARKETS = {"SPY": "spy", "NIFTY Bank": "nifty_bank"}
COLORS = ["#64e1cb", "#9086ff", "#6eb8ff", "#f5bd68", "#fb819b"]
TEST_CASES = {
    "test_next_session_labels": "Next-session labels, including flat closes",
    "test_future_prices_do_not_change_prior_features": "Future prices cannot change earlier features",
    "test_fold_boundaries": "Chronological split and expanding fold boundaries",
    "test_known_missing_bar_does_not_create_cross_gap_labels_or_baseline": "Known missing bars do not create cross-gap samples",
    "test_same_test_dates_across_models_and_ablation_arms": "Identical test dates across models and SPY feature sets",
}

st.set_page_config(page_title="Next-Day Market Direction Prediction", layout="wide")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width:1440px;padding-top:2.5rem}
[data-testid="stMetric"] {background:#131e2e;border:1px solid #263751;
    border-radius:12px;padding:1rem}
h1 {letter-spacing:-.045em}
</style>
""", unsafe_allow_html=True)


def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#101827", plot_bgcolor="#101827",
                      margin=dict(l=25, r=25, t=25, b=35), legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None)


def percent(frame, names):
    return frame.assign(**{name: frame[name] * 100 for name in names})


def verification():
    report = ROOT / "results" / "test_report.xml"
    st.caption("Pytest checks of the experiment pipeline using deterministic synthetic fixtures.")
    if not report.exists():
        st.info("Run pytest with --junitxml=results/test_report.xml to populate this view.")
        return
    try:
        cases = ElementTree.parse(report).getroot().findall(".//testcase")
    except ElementTree.ParseError:
        st.error("The pytest report could not be read. Regenerate it with pytest.")
        return
    rows = []
    for case in cases:
        name = case.attrib["name"]
        status = next((tag.capitalize() for tag in ("failure", "error", "skipped")
                       if case.find(tag) is not None), "Passed")
        rows.append({"Test case": TEST_CASES.get(name, name), "Status": status,
                     "Seconds": float(case.get("time", 0))})
    if rows:
        st.metric("Passed", f"{sum(row['Status'] == 'Passed' for row in rows)} / {len(rows)}")
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No test cases were recorded in the report.")


def paper_comparison(scores, config, variant):
    paper = pd.read_csv(ROOT / "docs/paper_table1.csv").rename(columns={
        "accuracy": "Qin accuracy (%)", "roc_auc": "Qin ROC-AUC",
    })
    paper["Qin accuracy (%)"] *= 100
    our = percent(scores, ["accuracy"]).rename(columns={
        "accuracy": "Our accuracy (%)", "roc_auc": "Our ROC-AUC",
    })
    table = paper[["model", "Qin accuracy (%)", "Qin ROC-AUC"]].merge(
        our[["model", "Our accuracy (%)", "Our ROC-AUC"]], how="outer", on="model"
    )
    table["Accuracy difference (pp)"] = table["Our accuracy (%)"] - table["Qin accuracy (%)"]
    st.dataframe(table.round(4), hide_index=True)
    st.caption(f"Qin's majority-class baseline corresponds to Always up. Our selected arm is {variant}.")
    source = config["sources"][0]
    st.dataframe(pd.DataFrame([
        ["Source and coverage", "Yahoo Finance, 2010 through part of 2026",
         f"{source['provider']}, {source['first_session']} to {source['last_session']}"],
        ["Holdout target dates", "Exact dates unspecified",
         f"{config['test_first_target'][:10]} to {config['test_last_target'][:10]}"],
        ["Features", "21 indicators including volume and cross-asset inputs",
         f"{len(config['variants'][variant]['features'])} inputs; no volume; cross-asset inputs use prior dates"],
        ["Validation", "80/20 chronology and time-series CV; exact folds unspecified",
         "80/20 chronology, four expanding folds, strict label-date cutoff, threshold 0.5"],
    ], columns=["Setting", "Qin", "This run"]), hide_index=True)
    st.markdown("[Qin, Table 1, p. 416](https://journals.zeuspress.org/index.php/conference/article/download/1343/1306)")


def main():
    st.title("Next-Day Market Direction Prediction")
    st.caption("A Research Benchmark and Cross-Market Evaluation")
    direct_benchmark = st.query_params.get("view") in {"tests", "benchmark"}
    mode = st.radio("Dashboard view", ["Instrument comparison", "Research benchmark"],
                    index=int(direct_benchmark), horizontal=True)
    if mode == "Instrument comparison":
        show_comparison(chart, ROOT)
        return
    controls = st.columns(3)
    market = controls[0].selectbox("Market", list(MARKETS))
    path = ROOT / "results" / MARKETS[market]
    config_file = path / "run_config.json"
    if not config_file.exists():
        st.info("Run the experiment to generate this market's results.")
        return
    config = json.loads(config_file.read_text())
    if config["fixture"]:
        st.warning("Synthetic fixture. Research results require historical market prices.")
    metrics = pd.read_csv(path / "metrics.csv")
    predictions = pd.read_csv(path / "predictions.csv", parse_dates=["feature_date", "target_date"])
    validation = pd.read_csv(path / "validation.csv")
    variant = controls[1].selectbox("Feature set", metrics.variant.unique())
    scores = metrics.loc[metrics.variant.eq(variant)].copy()
    models = list(config["variants"][variant]["models"])
    selected = controls[2].selectbox("Model to inspect", scores.model, index=2)
    pred = predictions.loc[predictions.variant.eq(variant)]
    selected_pred = pred.loc[pred.model.eq(selected)]
    selected_row = scores.set_index("model").loc[selected]
    always = scores.loc[scores.model.eq("Always up"), "accuracy"].item()
    previous = scores.loc[scores.model.eq("Previous direction"), "accuracy"].item()
    best = scores.loc[scores.model.isin(models)].sort_values("accuracy", ascending=False).iloc[0]
    cards = st.columns(4)
    cards[0].metric("Test sessions", f"{int(best.n_test):,}")
    cards[1].metric("Up sessions", f"{best.up_fraction:.2%}")
    cards[2].metric(f"Accuracy · {best.model}", f"{best.accuracy:.2%}")
    cards[3].metric("Always-up accuracy", f"{always:.2%}")
    st.caption(f"Holdout target dates {best.first_target_date} to {best.last_target_date} · "
               f"{int(best.n_up)} up · {int(best.n_down_flat)} down/flat · "
               f"{config['train_rows']:,} training samples")

    tabs = ["Model comparison", "Confusion & ROC", "Test-date errors", "Validation & downloads"]
    if market == "SPY" and not config["fixture"]:
        tabs += ["Qin benchmark", "Feature ablation"]
    tabs += ["Pipeline test cases"]
    default_tab = "Pipeline test cases" if st.query_params.get("view") == "tests" else None
    views = st.tabs(tabs, default=default_tab)
    with views[0]:
        scores["vs_always_up_pp"] = (scores.accuracy - always) * 100
        scores["vs_previous_direction_pp"] = (scores.accuracy - previous) * 100
        percentage = ["accuracy", "balanced_accuracy", "up_f1", "down_flat_recall"]
        shown = percent(scores, percentage)
        metric_columns = {name: st.column_config.NumberColumn(
            name.replace("_", " ").capitalize() + " (%)", format="%.2f"
        ) for name in percentage}
        st.dataframe(shown[["model", *percentage, "roc_auc", "vs_always_up_pp", "vs_previous_direction_pp"]]
                     .sort_values("accuracy", ascending=False).round(4),
                     hide_index=True, column_config=metric_columns)
        chart(px.bar(shown, x="model", y=["accuracy", "balanced_accuracy"], barmode="group",
                     color_discrete_sequence=COLORS, labels={"value": "Score (%)", "model": "Model"}))
    with views[1]:
        matrix_column, roc_column = st.columns(2)
        with matrix_column:
            st.subheader(f"Confusion matrix · {selected}")
            matrix = [[selected_row.tn, selected_row.fp], [selected_row.fn, selected_row.tp]]
            heat = px.imshow(matrix, x=["Down/flat", "Up"], y=["Down/flat", "Up"],
                             labels={"x": "Predicted", "y": "Actual", "color": "Sessions"},
                             text_auto=True, color_continuous_scale="Teal")
            chart(heat)
        with roc_column:
            st.subheader("ROC curves")
            roc = go.Figure()
            roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                            line=dict(color="#8694a8", dash="dash"))
            for model, color in zip(models, COLORS):
                rows = pred.loc[pred.model.eq(model)]
                auc = scores.loc[scores.model.eq(model), "roc_auc"].item()
                if pd.isna(auc):
                    continue
                fpr, tpr, _ = roc_curve(rows.actual, rows.probability_up)
                roc.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{model} ({auc:.3f})",
                                line=dict(color=color))
            roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
            chart(roc)
    with views[2]:
        st.subheader(f"Misclassified sessions · {selected}")
        first = selected_pred.target_date.min().date()
        last = selected_pred.target_date.max().date()
        dates = st.date_input("Target date range", (first, last), min_value=first, max_value=last,
                              key=f"dates-{market}")
        errors = selected_pred.loc[selected_pred.actual.ne(selected_pred.prediction)].copy()
        if len(dates) == 2:
            errors = errors.loc[errors.target_date.between(*map(pd.Timestamp, dates))]
        errors["Return (%)"] = 100 * errors.target_return
        errors["Error"] = errors.actual.map({1: "Missed up day", 0: "False up call"})
        st.caption(f"{len(errors)} errors in the selected date range. Up = 1, down/flat = 0.")
        chart(px.scatter(errors, x="target_date", y="Return (%)", color="Error",
                         hover_data=["feature_date", "probability_up"], color_discrete_sequence=COLORS))
        st.dataframe(errors[["feature_date", "target_date", "actual", "prediction", "probability_up",
                             "feature_close", "target_close", "Return (%)"]], hide_index=True)
    with views[3]:
        fold_scores = validation.loc[validation.variant.eq(variant)]
        st.dataframe(fold_scores.pivot(index="model", columns="fold", values="accuracy")
                     .mul(100).round(2))
        st.caption("Validation accuracy (%) for the selected configuration in each expanding fold.")
        st.dataframe(pd.DataFrame(config["folds"]), hide_index=True)
        for column, file in zip(st.columns(4), ["metrics.csv", "predictions.csv", "run_config.json", "validation.csv"]):
            column.download_button(f"Download {file}", (path / file).read_bytes(),
                                   file_name=f"{MARKETS[market]}_{file}", on_click="ignore")
    if "Qin benchmark" in tabs:
        with views[4]:
            st.subheader("Partial reproduction of Qin (2026)")
            paper_comparison(scores, config, variant)
        with views[5]:
            if metrics.variant.nunique() < 2:
                st.info("The saved SPY run has one feature arm.")
            else:
                table = metrics.pivot(index="model", columns="variant", values="accuracy") * 100
                table["Cross-asset minus price-only (pp)"] = table["Price + cross-asset"] - table["Price only"]
                st.dataframe(table.round(2))
                st.caption("Both arms use the same training rows, folds, test dates, model grids and threshold. "
                           "Each arm selects its settings using training folds.")
    with views[-1]:
        verification()


main()

