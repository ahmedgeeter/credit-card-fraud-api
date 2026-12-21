import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES
from src.train import best_f1_threshold, load_data, split_by_time, threshold_metrics


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(100, len(FEATURES))), columns=FEATURES)
    df["Time"] = rng.permutation(100)
    df["Class"] = 0
    return df


def test_split_never_trains_on_the_future(frame, tmp_path):
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    train, val, test = split_by_time(load_data(path))
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    assert train["Time"].max() < val["Time"].min()
    assert val["Time"].max() < test["Time"].min()


def test_repeated_rows_are_dropped(frame, tmp_path):
    path = tmp_path / "data.csv"
    pd.concat([frame, frame.head(10)]).to_csv(path, index=False)
    assert len(load_data(path)) == 100


def test_threshold_separates_a_separable_case():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    threshold = best_f1_threshold(y, scores)
    assert threshold == 0.6
    result = threshold_metrics(y, scores, threshold)
    assert (result["precision"], result["recall"]) == (1.0, 1.0)


def test_metrics_count_errors():
    result = threshold_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
    assert result["precision"] == 0.5 and result["recall"] == 0.5
    assert result["false_positives"] == 1 and result["false_negatives"] == 1
