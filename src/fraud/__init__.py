"""fraud - imbalanced classification with cost-based threshold selection.

The package demonstrates the parts of classification that *only* matter when the
classes are imbalanced and errors have asymmetric cost:

    data      -> a reproducible, fraud-like dataset with a transaction amount
    model     -> baseline + class-weighted + resampled (SMOTE) pipelines
    evaluate  -> imbalance-aware metrics, PR curves, and a confusion matrix
    cost      -> turn predicted probabilities + amounts into expected dollar cost,
                 and pick the decision threshold that minimises it
"""

from .data import generate_fraud_data, train_test_split_fraud
from .model import build_models, evaluate_cv
from .evaluate import classification_report_at, threshold_metrics
from .cost import expected_cost, optimal_threshold, CostModel

__all__ = [
    "generate_fraud_data",
    "train_test_split_fraud",
    "build_models",
    "evaluate_cv",
    "classification_report_at",
    "threshold_metrics",
    "expected_cost",
    "optimal_threshold",
    "CostModel",
]
__version__ = "1.0.0"
