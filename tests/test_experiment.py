import json

import numpy as np
import pandas as pd
import pytest

from experiment import chronological_split, expanding_folds, run
from features import make_features
from monte_carlo import next_up_probability


@pytest.fixture
def bars():
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2020-01-01", periods=370).delete([72, 120])
    close = 100 * np.exp(rng.normal(0, 0.01, len(dates)).cumsum())
    close[150] = close[149]
    return pd.DataFrame({"adj_close": close}, index=dates.rename("date"))


def test_next_session_labels(bars):
    frame, _ = make_features(bars)
    expected = bars.assign(next_date=bars.index.to_series().shift(-1),
                           next_close=bars.adj_close.shift(-1))
    joined = expected.loc[frame.feature_date]
    assert frame.target_date.tolist() == joined.next_date.tolist()
    assert frame.actual.tolist() == (joined.next_close > joined.adj_close).astype(int).tolist()
    assert frame.loc[frame.feature_date.eq(bars.index[149]), "actual"].item() == 0
    assert frame.feature_date.max() == bars.index[-2]


def test_future_prices_do_not_change_prior_features(bars):
    cutoff = bars.index[200]
    revised = bars.copy()
    revised.loc[cutoff:, "adj_close"] *= 2
    original, names = make_features(bars, {"OTHER": bars})
    modified, _ = make_features(revised, {"OTHER": revised})
    columns = ["feature_date", *names]
    pd.testing.assert_frame_equal(
        original.loc[original.feature_date < cutoff, columns],
        modified.loc[modified.feature_date < cutoff, columns],
    )
    assert (original.source_OTHER_date < original.feature_date).all()
    assert not {"actual", "target_close", "target_return", "target_date"} & set(names)
    pd.testing.assert_series_equal(
        next_up_probability(bars.adj_close, 63).loc[:bars.index[199]],
        next_up_probability(revised.adj_close, 63).loc[:bars.index[199]],
    )


def test_fold_boundaries(bars):
    frame, _ = make_features(bars)
    training, test = chronological_split(frame)
    train = frame.iloc[training]
    assert train.target_date.max() < frame.feature_date.iloc[test[0]]
    assert test[0] == int(len(frame) * 0.8)
    sizes = []
    for earlier, later in expanding_folds(train):
        assert train.target_date.iloc[earlier].max() < train.feature_date.iloc[later].min()
        assert earlier[0] == 0
        sizes.append(len(earlier))
    assert sizes == sorted(set(sizes))


def test_known_missing_bar_does_not_create_cross_gap_labels_or_baseline(bars):
    gap = bars.index[200]
    trimmed = bars.drop(gap)
    trimmed.attrs["missing_sessions"] = [str(gap.date())]
    frame, _ = make_features(trimmed)
    assert not frame.feature_date.isin(bars.index[199:202]).any()
    assert not (frame.feature_date.lt(gap) & frame.target_date.gt(gap)).any()


def test_same_test_dates_across_models_and_ablation_arms(bars, tmp_path):
    price = tmp_path / "price.csv"
    cross = tmp_path / "cross.csv"
    bars.to_csv(price)
    bars.iloc[60:].to_csv(cross)
    run("FIXTURE", price, tmp_path, {"OTHER": cross}, fixture=True, gbm_lookback=63)
    pred = pd.read_csv(tmp_path / "predictions.csv")
    sequences = [
        list(zip(group.feature_date, group.target_date, group.actual))
        for _, group in pred.groupby(["model", "variant"])
    ]
    assert len(sequences) == 12
    assert all(sequence == sequences[0] for sequence in sequences)
    assert len(set(sequences[0])) == len(sequences[0])
    config = json.loads((tmp_path / "run_config.json").read_text())
    assert config["fixture"]
    assert config["gbm_direction_baseline"]["lookback"] == 63

