"""A reproducible, fraud-like transaction dataset.

Real card-fraud datasets (e.g. the Kaggle ULB set) are large downloads and
license-restricted, which makes a project hard to reproduce. Instead we generate
a synthetic dataset whose *structure* mirrors the real problem:

  * Severe class imbalance (~2% fraud) — the defining feature of the domain.
  * A signal that is real but imperfect: fraud is more likely on unusual
    amounts, at odd hours, and for certain behavioural features.
  * A genuine ``amount`` column, because the **cost** of a missed fraud scales
    with the transaction size. That column is what makes threshold selection a
    business decision rather than a default.

The generating process is fully documented and seeded, so anyone re-running this
gets identical data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
FRAUD_RATE = 0.02  # ~2% positives, typical for card fraud


def generate_fraud_data(
    n_samples: int = 30_000,
    fraud_rate: float = FRAUD_RATE,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate ``(X, y)`` with ``y`` = 1 for fraud.

    Features
    --------
    amount        : transaction value in dollars (log-normal; fraud skews larger)
    hour          : hour of day 0-23 (fraud concentrates at night)
    n_txn_1h      : transactions by this card in the last hour (velocity)
    avg_amount    : card's historical average amount
    amount_ratio  : amount / (avg_amount + 1) -> spikes for fraud
    foreign       : 1 if transaction is cross-border
    distance_km   : distance from the card's usual location
    """
    rng = np.random.default_rng(seed)
    n_fraud = int(round(n_samples * fraud_rate))
    n_legit = n_samples - n_fraud

    def _block(n: int, fraud: bool) -> pd.DataFrame:
        # Fraud transactions are larger, later, faster, further, more foreign.
        amount = rng.lognormal(mean=4.4 if fraud else 3.6,
                               sigma=1.1 if fraud else 0.9, size=n)
        hour = (rng.normal(2 if fraud else 14, 4, size=n).round() % 24).astype(int)
        n_txn_1h = rng.poisson(4 if fraud else 1, size=n)
        avg_amount = rng.lognormal(mean=3.6, sigma=0.6, size=n)
        amount_ratio = amount / (avg_amount + 1.0)
        foreign = rng.binomial(1, 0.35 if fraud else 0.05, size=n)
        distance_km = rng.exponential(800 if fraud else 30, size=n)
        return pd.DataFrame({
            "amount": amount,
            "hour": hour,
            "n_txn_1h": n_txn_1h,
            "avg_amount": avg_amount,
            "amount_ratio": amount_ratio,
            "foreign": foreign,
            "distance_km": distance_km,
        })

    legit = _block(n_legit, fraud=False)
    fraud = _block(n_fraud, fraud=True)
    X = pd.concat([legit, fraud], ignore_index=True)
    y = pd.Series([0] * n_legit + [1] * n_fraud, name="is_fraud")

    # Shuffle so the classes aren't ordered (which would break naive splits).
    order = rng.permutation(len(X))
    X = X.iloc[order].reset_index(drop=True)
    y = y.iloc[order].reset_index(drop=True)
    return X, y


def train_test_split_fraud(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split — essential with 2% positives, or a test fold could end
    up with almost no fraud and a meaningless evaluation."""
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
