"""Train, select and evaluate the fraud model.

The data is split by time: the oldest 60% trains the candidates, the next 20%
picks the model and its threshold, and the newest 20% is scored once at the end.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import FEATURES, MODEL_PATH, RAW_DATA_PATH, REPORTS_DIR, SEED, TARGET


def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the CSV, drop repeated rows and sort by time.

    A repeated row could otherwise land on both sides of a split.
    """
    df = pd.read_csv(path).drop_duplicates()
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the oldest 60%, the next 20% and the newest 20% of the rows."""
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def candidates() -> dict[str, BaseEstimator]:
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=SEED,
        ),
    }


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def ranking_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }


def threshold_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return {
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def bootstrap_interval(
    y: np.ndarray, scores: np.ndarray, threshold: float, rounds: int = 500
) -> dict[str, list[float]]:
    """95% intervals from resampling frauds and normal rows separately."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == 1), np.flatnonzero(y == 0)]
    samples = []
    for _ in range(rounds):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        at_threshold = threshold_metrics(y[idx], scores[idx], threshold)
        samples.append(
            {
                **ranking_metrics(y[idx], scores[idx]),
                "precision": at_threshold["precision"],
                "recall": at_threshold["recall"],
            }
        )
    frame = pd.DataFrame(samples)
    return {c: [float(v) for v in frame[c].quantile([0.025, 0.975])] for c in frame}


def main() -> None:
    train, val, test = split_by_time(load_data())
    y_train, y_val, y_test = (part[TARGET].to_numpy() for part in (train, val, test))

    fitted, validation = {}, {}
    for name, model in candidates().items():
        fitted[name] = model.fit(train[FEATURES], y_train)
        scores = model.predict_proba(val[FEATURES])[:, 1]
        validation[name] = ranking_metrics(y_val, scores)
        print(f"{name:20s} validation {validation[name]}")

    best = max(validation, key=lambda name: validation[name]["pr_auc"])
    model = fitted[best]
    threshold = best_f1_threshold(y_val, model.predict_proba(val[FEATURES])[:, 1])

    scores = model.predict_proba(test[FEATURES])[:, 1]
    report = {
        "selected_model": best,
        "threshold": threshold,
        "split": {
            name: {"rows": len(y), "frauds": int(y.sum())}
            for name, y in (("train", y_train), ("validation", y_val), ("test", y_test))
        },
        "validation": validation,
        "test": {
            **ranking_metrics(y_test, scores),
            **threshold_metrics(y_test, scores, threshold),
        },
        "test_95_interval": bootstrap_interval(y_test, scores, threshold),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "name": best}, MODEL_PATH)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
