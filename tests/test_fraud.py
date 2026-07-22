"""Tests for the imbalanced-classification workflow."""

from __future__ import annotations

import numpy as np
import pytest

from fraud import (
    CostModel,
    build_models,
    evaluate_cv,
    expected_cost,
    generate_fraud_data,
    optimal_threshold,
    threshold_metrics,
    train_test_split_fraud,
)


@pytest.fixture(scope="module")
def data():
    X, y = generate_fraud_data(n_samples=6000, seed=0)
    return train_test_split_fraud(X, y)


# --- data ------------------------------------------------------------------- #

def test_dataset_is_imbalanced_and_reproducible():
    X1, y1 = generate_fraud_data(n_samples=5000, seed=1)
    X2, y2 = generate_fraud_data(n_samples=5000, seed=1)
    assert 0.01 < y1.mean() < 0.05          # rare positive class
    assert (y1 == y2).all()                  # deterministic for a fixed seed
    assert list(X1.columns) == list(X2.columns)
    assert "amount" in X1.columns


def test_split_is_stratified(data):
    X_train, X_test, y_train, y_test = data
    # Fraud rate preserved across the split (within a small tolerance).
    assert abs(y_train.mean() - y_test.mean()) < 0.01


# --- cost model ------------------------------------------------------------- #

def test_expected_cost_counts_missed_fraud_and_false_alarms():
    # 2 frauds (amounts 100, 200) + 2 legit; proba flags row 0 and row 2.
    y = np.array([1, 1, 0, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])
    amounts = np.array([100.0, 200.0, 50.0, 50.0])
    cm = CostModel(review_cost=5.0)
    # threshold 0.5: row0 fraud caught, row1 fraud MISSED (-> 200),
    #                row2 legit FLAGGED (-> 5), row3 legit ok.
    assert expected_cost(y, proba, 0.5, amounts, cm) == pytest.approx(205.0)


def test_cost_model_rejects_negative_review_cost():
    with pytest.raises(ValueError):
        CostModel(review_cost=-1.0)


def test_optimal_threshold_minimises_cost():
    y = np.array([1, 1, 0, 0, 0])
    proba = np.array([0.95, 0.6, 0.4, 0.2, 0.1])
    amounts = np.array([1000.0, 1000.0, 10.0, 10.0, 10.0])
    cm = CostModel(review_cost=5.0)
    best_t, thresholds, costs = optimal_threshold(y, proba, amounts, cm)
    # The chosen threshold must achieve the global minimum on the grid.
    assert costs.min() == pytest.approx(
        expected_cost(y, proba, best_t, amounts, cm)
    )
    # With huge fraud amounts and cheap reviews, catching both frauds is optimal.
    assert best_t <= 0.6


# --- metrics ---------------------------------------------------------------- #

def test_threshold_metrics_confusion_counts():
    y = np.array([1, 0, 1, 0])
    proba = np.array([0.9, 0.8, 0.2, 0.1])
    m = threshold_metrics(y, proba, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


# --- models ----------------------------------------------------------------- #

def test_models_fit_and_predict_proba(data):
    X_train, X_test, y_train, y_test = data
    for name, pipe in build_models().items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        assert proba.shape == (len(X_test),)
        assert ((proba >= 0) & (proba <= 1)).all()


def test_real_model_beats_baseline_on_pr_auc(data):
    X_train, _, y_train, _ = data
    cv = evaluate_cv(build_models(), X_train, y_train, n_splits=3)
    baseline = cv.loc[cv["model"] == "baseline", "pr_auc_mean"].iloc[0]
    best = cv["pr_auc_mean"].max()
    # A real model must massively outperform the majority-class baseline.
    assert best > 5 * baseline
