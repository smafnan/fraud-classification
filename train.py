"""Run the full imbalanced-classification loop end to end.

    python train.py [--output-dir reports] [--review-cost 5.0]

Highlights:
  * Compares four models by PR-AUC (the right metric for 2% positives).
  * Shows how useless accuracy is here (the baseline scores 98% and catches no fraud).
  * Selects the decision threshold by **minimising expected dollar cost**, and
    quantifies the saving over the naive 0.5 threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score

from src.fraud import (
    CostModel,
    build_models,
    evaluate_cv,
    expected_cost,
    generate_fraud_data,
    optimal_threshold,
    threshold_metrics,
    train_test_split_fraud,
)
from src.fraud.evaluate import plot_confusion, plot_cost_curve, plot_pr_curve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train + evaluate a fraud classifier.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--review-cost", type=float, default=5.0,
                        help="Dollar cost of investigating a false alarm.")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cost_model = CostModel(review_cost=args.review_cost)

    print("1) Generating data ...")
    X, y = generate_fraud_data()
    X_train, X_test, y_train, y_test = train_test_split_fraud(X, y)
    print(f"   train={len(X_train)}  test={len(X_test)}  "
          f"fraud rate={y.mean():.2%}")

    print("\n2) Cross-validating models (5-fold, scored by PR-AUC) ...")
    models = build_models()
    cv = evaluate_cv(models, X_train, y_train)
    print(cv.to_string(index=False))

    best_name = cv.iloc[0]["model"]
    print(f"\n   Best model by PR-AUC: '{best_name}'")

    print(f"\n3) Refitting '{best_name}' and scoring the test set ...")
    best = models[best_name]
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]

    # The accuracy trap: report it only to show why it's misleading.
    acc_default = accuracy_score(y_test, (proba >= 0.5).astype(int))
    print(f"   Accuracy @ 0.5 = {acc_default:.4f}  <-- looks great, but:")
    print("   " + _report(y_test, proba, 0.5))

    print("\n4) Choosing a threshold by minimising expected cost ...")
    amounts = X_test["amount"].to_numpy()
    best_t, thresholds, costs = optimal_threshold(
        y_test.to_numpy(), proba, amounts, cost_model
    )
    cost_default = expected_cost(y_test.to_numpy(), proba, 0.5, amounts, cost_model)
    cost_best = expected_cost(y_test.to_numpy(), proba, best_t, amounts, cost_model)
    cost_donothing = amounts[y_test.to_numpy().astype(bool)].sum()  # flag nothing

    print(f"   Do-nothing loss (flag no fraud): ${cost_donothing:,.0f}")
    print(f"   Cost @ default t=0.5:            ${cost_default:,.0f}")
    print(f"   Cost @ optimal t={best_t:.3f}:          ${cost_best:,.0f}")
    saving = cost_default - cost_best
    print(f"   --> Optimal threshold saves ${saving:,.0f} "
          f"({100 * saving / max(cost_default, 1):.0f}%) vs the 0.5 default.")
    print("\n   At the optimal threshold:")
    print("   " + _report(y_test, proba, best_t))

    print("\n5) Writing figures + report ...")
    ap = plot_pr_curve(y_test, proba, args.output_dir / "pr_curve.png")
    plot_cost_curve(thresholds, costs, best_t, cost_default,
                    args.output_dir / "cost_curve.png")
    plot_confusion(y_test, proba, best_t, args.output_dir / "confusion.png")

    report = {
        "cv": cv.to_dict(orient="records"),
        "best_model": best_name,
        "test_pr_auc": ap,
        "accuracy_at_0.5": float(acc_default),
        "review_cost": args.review_cost,
        "threshold_default": threshold_metrics(y_test, proba, 0.5),
        "threshold_optimal": threshold_metrics(y_test, proba, best_t),
        "cost_donothing": float(cost_donothing),
        "cost_default": float(cost_default),
        "cost_optimal": float(cost_best),
        "cost_saving_vs_default": float(saving),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump(best, args.output_dir / "model.joblib")
    print(f"   Saved to {args.output_dir}/")
    return 0


def _report(y_true, proba, t: float) -> str:
    from src.fraud import classification_report_at
    return classification_report_at(y_true, proba, t)


if __name__ == "__main__":
    raise SystemExit(main())
