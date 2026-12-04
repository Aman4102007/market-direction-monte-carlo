"""Tune on expanding folds and export a fixed chronological holdout."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from features import load_bars, make_features
from monte_carlo import next_up_probability

SEED = 42
THRESHOLD = 0.5
ALWAYS = "Always up"
PREVIOUS = "Previous direction"
GBM = "GBM next-up"


def frozen_models():
    return {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
            {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
            {"max_depth": [3, 6, 12], "min_samples_leaf": [5, 25]},
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=150, random_state=SEED, n_jobs=1, eval_metric="logloss"),
            {"max_depth": [2, 4], "learning_rate": [0.03, 0.1]},
        ),
    }


def known_labels(frame, indices, cutoff):
    return indices[frame.target_date.iloc[indices].lt(cutoff).to_numpy()]


def chronological_split(frame):
    split = int(len(frame) * 0.8)
    candidate = np.arange(split)
    test = np.arange(split, len(frame))
    train = known_labels(frame, candidate, frame.feature_date.iloc[test[0]])
    return train, test


def expanding_folds(train):
    folds = []
    for earlier, later in TimeSeriesSplit(n_splits=4).split(train):
        folds.append((known_labels(train, earlier, train.feature_date.iloc[later[0]]), later))
    return folds


def probability_columns(model, X):
    return model.predict_proba(X)[:, 1]


def fit_variant(train, names, folds):
    fitted = {}
    validation = []
    params = {}
    for name, (model, grid) in frozen_models().items():
        search = GridSearchCV(model, grid, scoring="accuracy", cv=folds, error_score="raise")
        with threadpool_limits(limits=1):
            search.fit(train[names], train.actual)
        fitted[name] = search.best_estimator_
        estimator_params = search.best_estimator_.get_params()
        if name == "XGBoost":
            # JSON has no NaN literal. Preserve XGBoost's default missing-value sentinel.
            estimator_params["missing"] = "NaN"
        params[name] = {
            "selected": search.best_params_,
            "grid": grid,
            "estimator": estimator_params,
        }
        for index in range(len(folds)):
            validation.append({
                "model": name, "fold": index + 1,
                "accuracy": search.cv_results_[f"split{index}_test_score"][search.best_index_],
            })
    for index, (_, later) in enumerate(folds, 1):
        rows = train.iloc[later]
        for name, prediction in [(ALWAYS, np.ones(len(rows))), (PREVIOUS, rows.previous_direction)]:
            validation.append({
                "model": name, "fold": index,
                "accuracy": accuracy_score(rows.actual, prediction),
            })
    return fitted, validation, params


def evaluate(test, names, fitted, variant, gbm_probability=None):
    with threadpool_limits(limits=1):
        scored = {
            name: probability_columns(model, test[names]) for name, model in fitted.items()
        }
    if gbm_probability is not None:
        scored[GBM] = gbm_probability
    hard = {ALWAYS: np.ones(len(test), dtype=int), PREVIOUS: test.previous_direction.to_numpy()}
    hard.update({name: (p >= THRESHOLD).astype(int) for name, p in scored.items()})
    metrics, predictions = [], []
    actual = test.actual
    for name, prediction in hard.items():
        probability = scored.get(name)
        tn, fp, fn, tp = confusion_matrix(actual, prediction, labels=[0, 1]).ravel()
        row = dict(
            variant=variant, model=name, n_test=len(test), n_up=int(actual.sum()),
            n_down_flat=int(len(test) - actual.sum()), up_fraction=actual.mean(),
            first_feature_date=test.feature_date.iloc[0], last_feature_date=test.feature_date.iloc[-1],
            first_target_date=test.target_date.iloc[0], last_target_date=test.target_date.iloc[-1],
            accuracy=accuracy_score(actual, prediction),
            balanced_accuracy=balanced_accuracy_score(actual, prediction),
            up_f1=f1_score(actual, prediction, zero_division=0),
            down_flat_recall=tn / (tn + fp) if tn + fp else np.nan,
            roc_auc=roc_auc_score(actual, probability) if probability is not None and
            actual.nunique() == 2 else np.nan,
            tn=tn, fp=fp, fn=fn, tp=tp,
        )
        metrics.append(row)
        predictions.append(test[[
            "feature_date", "target_date", "feature_close", "target_close", "target_return", "actual",
        ]].assign(variant=variant, model=name, prediction=prediction,
                  probability_up=np.nan if probability is None else probability))
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def provenance(path, ticker, bars, accepted_close):
    sidecar = path.with_suffix(".source.json")
    source = json.loads(sidecar.read_text()) if sidecar.exists() else {
        "provider": "Local CSV (user-supplied)",
        "price_adjustment": "Supplied Adj Close, or Close accepted by explicit setting"
        if accepted_close else "Supplied Adj Close",
    }
    if source.get("ticker", ticker) != ticker:
        raise ValueError(f"{path} metadata ticker is not {ticker}")
    return dict(
        source, ticker=ticker, csv=path.as_posix(), sha256=sha256(path.read_bytes()).hexdigest(),
        first_session=str(bars.index[0].date()), last_session=str(bars.index[-1].date()), rows=len(bars),
    )


def run(ticker, path, output, cross_paths=None, close_is_adjusted=False, fixture=False,
        gbm_lookback=None):
    bars = load_bars(path, close_is_adjusted)
    cross = {symbol: load_bars(file) for symbol, file in (cross_paths or {}).items()}
    full, all_features = make_features(bars, cross)
    train_index, test_index = chronological_split(full)
    train, test = full.iloc[train_index], full.iloc[test_index]
    folds = expanding_folds(train)
    gbm = None
    if gbm_lookback is not None:
        gbm = next_up_probability(bars.adj_close, gbm_lookback)
        if gbm.reindex(test.feature_date).isna().any():
            raise ValueError("Insufficient calibration history for the GBM direction comparison.")
    configuration = {
        "ticker": ticker, "fixture": fixture, "seed": SEED, "threshold": THRESHOLD,
        "sources": [provenance(path, ticker, bars, close_is_adjusted)] + [
            provenance(cross_paths[symbol], symbol, series, False) for symbol, series in cross.items()
        ],
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost")},
        "selection_metric": "accuracy",
        "compute_threads": 1,
        "split": "80/20 chronological with a strict prior-session label cutoff before each block",
        "cutoff": "After target-market session close when final daily bars are available",
        "cross_asset_availability": "Only the latest strictly earlier local session date, within 7 days.",
        "target": "1 if adjusted close at the next listed session exceeds today's adjusted close",
        "train_rows": len(train), "train_up": int(train.actual.sum()), "test_rows": len(test),
        "train_first_feature": train.feature_date.iloc[0], "train_last_feature": train.feature_date.iloc[-1],
        "train_last_target": train.target_date.iloc[-1],
        "test_first_feature": test.feature_date.iloc[0], "test_last_feature": test.feature_date.iloc[-1],
        "test_first_target": test.target_date.iloc[0], "test_last_target": test.target_date.iloc[-1],
        "folds": [{
            "fold": index, "train_rows": len(earlier), "validation_rows": len(later),
            "train_last_target": train.target_date.iloc[earlier[-1]],
            "validation_first_feature": train.feature_date.iloc[later[0]],
            "validation_last_feature": train.feature_date.iloc[later[-1]],
            "validation_last_target": train.target_date.iloc[later[-1]],
        } for index, (earlier, later) in enumerate(folds, 1)],
        "variants": {},
    }
    variants = {"Price only": [name for name in all_features if not name.startswith("prior_")]}
    if gbm is not None:
        configuration["gbm_direction_baseline"] = {
            "lookback": gbm_lookback,
            "threshold": THRESHOLD,
            "method": "Analytic probability under a Gaussian daily log return, estimated through feature date",
        }
    if cross:
        variants["Price + cross-asset"] = all_features

    fitted_variants, validation_rows = {}, []
    for variant, names in variants.items():
        fitted, validation, params = fit_variant(train, names, folds)
        fitted_variants[variant] = fitted
        configuration["variants"][variant] = {"features": names, "models": params}
        validation_rows.extend(dict(row, variant=variant) for row in validation)
        if gbm is not None:
            for index, (_, later) in enumerate(folds, 1):
                rows = train.iloc[later]
                scores = gbm.reindex(rows.feature_date)
                if scores.notna().all():
                    validation_rows.append(dict(
                        variant=variant, model=GBM, fold=index,
                        accuracy=accuracy_score(rows.actual, scores.to_numpy() >= THRESHOLD),
                    ))

    metrics, predictions = [], []
    for variant, names in variants.items():
        probability = gbm.reindex(test.feature_date).to_numpy() if gbm is not None else None
        scores, labels = evaluate(test, names, fitted_variants[variant], variant, probability)
        metrics.append(scores)
        predictions.append(labels)

    output.mkdir(parents=True, exist_ok=True)
    pd.concat(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(output / "predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame(validation_rows).to_csv(output / "validation.csv", index=False)
    (output / "run_config.json").write_text(
        json.dumps(configuration, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )
    print(f"{ticker} | {len(train)} training rows | {len(test)} test rows | {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cross", action="append", metavar="SYMBOL=CSV", default=[])
    parser.add_argument("--close-is-adjusted", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    cross = {symbol: Path(path) for symbol, path in (item.split("=", 1) for item in args.cross)}
    run(args.ticker, args.csv, args.output, cross, args.close_is_adjusted, args.fixture)


if __name__ == "__main__":
    main()

