"""Model pipelines and cross-validation, tuned for imbalance.

Four approaches, increasing in sophistication about the imbalance:

    baseline    : DummyClassifier (always predict the majority = "not fraud").
                  Gets 98% accuracy and catches zero fraud — the cautionary tale
                  for why accuracy is the wrong metric here.
    logreg      : LogisticRegression with class_weight="balanced" — reweights the
                  loss so the rare class isn't ignored.
    logreg_smote: SMOTE oversampling + LogisticRegression — synthesises minority
                  examples instead of reweighting.
    gbr         : HistGradientBoostingClassifier with class weighting — the
                  strongest model; captures nonlinear fraud signals.

Models are scored by **average precision (PR-AUC)**, not accuracy or even ROC-AUC:
with 2% positives, PR-AUC is the metric that reflects performance on the rare,
important class.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE


def build_models() -> dict[str, Pipeline]:
    """Construct the candidate pipelines, keyed by name."""
    baseline = Pipeline([
        ("model", DummyClassifier(strategy="most_frequent")),
    ])

    logreg = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        )),
    ])

    # SMOTE must run *inside* the CV pipeline so it only ever sees training folds
    # — resampling before splitting would leak synthetic neighbours into the test
    # fold and inflate the score. imblearn's Pipeline enforces this.
    logreg_smote = ImbPipeline([
        ("scale", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])

    gbr = Pipeline([
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=300, l2_regularization=1.0,
            class_weight="balanced", random_state=RANDOM_STATE,
        )),
    ])

    return {
        "baseline": baseline,
        "logreg": logreg,
        "logreg_smote": logreg_smote,
        "gbr": gbr,
    }


def evaluate_cv(
    models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Stratified K-fold CV; report PR-AUC and ROC-AUC per model."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, pipe in models.items():
        ap = cross_val_score(pipe, X, y, cv=cv, scoring="average_precision")
        roc = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
        rows.append({
            "model": name,
            "pr_auc_mean": ap.mean(), "pr_auc_std": ap.std(),
            "roc_auc_mean": roc.mean(),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("pr_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
