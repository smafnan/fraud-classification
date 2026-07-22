"""Cost-based threshold selection — the core idea of this project.

A classifier outputs a probability. Turning that probability into a yes/no
decision requires a *threshold*, and the default of 0.5 is almost always wrong
for imbalanced, asymmetric-cost problems like fraud.

We make the cost explicit:

  * **False negative** (missed fraud): we lose the transaction ``amount``.
  * **False positive** (false alarm on a legit txn): we pay a fixed ``review_cost``
    (an analyst's time + customer friction).
  * True positives / true negatives cost nothing here (the win is the avoided loss).

Given those costs, the optimal threshold is the one that minimises expected total
cost on a validation set. This is a *business* decision expressed in dollars, not
a statistical default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Dollar costs of the two error types.

    ``review_cost`` is the cost of investigating a flagged transaction that turns
    out legitimate. Missed-fraud cost is the transaction amount itself, so it is
    supplied per-row rather than as a constant.
    """

    review_cost: float = 5.0

    def __post_init__(self) -> None:
        if self.review_cost < 0:
            raise ValueError(
                f"review_cost must be non-negative, got {self.review_cost}"
            )


def expected_cost(
    y_true: np.ndarray,
    proba: np.ndarray,
    threshold: float,
    amounts: np.ndarray,
    cost_model: CostModel,
) -> float:
    """Total dollar cost of acting on ``proba >= threshold``.

    cost = (sum of amounts of missed frauds) + review_cost * (false positives)
    """
    y_true = np.asarray(y_true).astype(bool)
    amounts = np.asarray(amounts, dtype=float)
    flagged = np.asarray(proba) >= threshold

    # Missed fraud: actually fraud, not flagged -> lose the amount.
    missed_fraud_cost = amounts[y_true & ~flagged].sum()
    # False alarm: not fraud, flagged -> pay the review cost.
    false_positive_cost = cost_model.review_cost * int((~y_true & flagged).sum())
    return float(missed_fraud_cost + false_positive_cost)


def optimal_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    amounts: np.ndarray,
    cost_model: CostModel,
    n_grid: int = 200,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Search a grid of thresholds for the one minimising expected cost.

    Returns ``(best_threshold, thresholds, costs)`` so the caller can also plot
    the full cost curve.
    """
    thresholds = np.linspace(0.0, 1.0, n_grid)
    costs = np.array([
        expected_cost(y_true, proba, t, amounts, cost_model) for t in thresholds
    ])
    best = float(thresholds[int(np.argmin(costs))])
    return best, thresholds, costs
