# Fraud Detection — Imbalanced Classification with Cost-Based Thresholds

A fraud classifier that refuses to trust accuracy or the default 0.5 threshold, and instead picks its decision point by minimizing expected dollar cost.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **AI Engineer Roadmap — Project 1.2**
> *Teaches: evaluation metrics that actually matter, resampling, threshold tuning.*
> *Done when: you can argue for a specific decision threshold based on business cost, not a default.*

## What it does

Trains and compares four classifiers on a synthetic, severely imbalanced (~2% fraud)
transaction dataset, then turns the winning model's probabilities into an actual decision by
choosing the threshold that **minimizes expected dollar cost** rather than accepting the
default 0.5 cutoff.

A model that predicts "never fraud" scores **98% accuracy** here and catches zero fraud —
which is exactly why this project never ranks models by accuracy:

| Model | PR-AUC | ROC-AUC |
| --- | ---: | ---: |
| `baseline` (predict majority) | 0.020 | 0.500 |
| **`logreg`** (class-weighted) | **0.952** | 0.993 |
| `logreg_smote` (SMOTE resampling) | 0.950 | 0.993 |
| `gbr` (class-weighted boosting) | 0.950 | 0.993 |

**PR-AUC** (average precision) is the headline metric: with 2% positives, a random classifier
scores 0.02, so PR-AUC reflects real skill on the rare class. ROC-AUC looks impressive for
every model here and hides how hard the problem is — a second trap.

Turning a probability into an action needs a threshold. The cost of each error type is made
explicit:

- **Missed fraud (false negative):** lose the transaction **amount**.
- **False alarm (false positive):** pay a fixed **review cost** (analyst time + customer friction), default $5.
- Correct decisions cost nothing.

| Strategy | Threshold | Precision | Recall | Expected cost |
| --- | ---: | ---: | ---: | ---: |
| Flag nothing | — | — | 0% | **$22,105** (all fraud lost) |
| Naive default | 0.500 | 0.525 | 0.973 | $799 |
| **Cost-optimal** | **0.834** | **0.786** | 0.953 | **$543** |

Raising the threshold from 0.5 to 0.834 sacrifices a little recall (0.973 → 0.953 — a few more
missed frauds) to cut false alarms by ~70% (132 → 39), for a 32% ($256) reduction in total
expected cost. Run `python train.py --review-cost 25` and the threshold rises further, because
false alarms now cost more — the threshold is a business lever, not a constant.

![Cost vs threshold](reports/cost_curve.png)
![Confusion matrix](reports/confusion.png)
![Precision-Recall curve](reports/pr_curve.png)

## Architecture

```mermaid
flowchart TD
    A["generate_fraud_data()\ndata.py"] --> B["train_test_split_fraud()\nstratified 75/25"]
    B --> C["build_models()\nbaseline, logreg, logreg_smote, gbr"]
    C --> D["evaluate_cv()\n5-fold StratifiedKFold, scored by PR-AUC"]
    D --> E["pick best model\nby mean PR-AUC"]
    E --> F["refit on full train set\npredict_proba on test set"]
    F --> G["optimal_threshold()\ngrid search minimizing expected_cost()"]
    G --> H["threshold_metrics() + plots\nPR curve, cost curve, confusion matrix"]
    H --> I["reports/metrics.json\nreports/*.png\nreports/model.joblib"]
```

`train.py` is the single entry point that wires the pipeline together end to end.
`src/fraud/` is a small, dependency-directional library: `cost.py` depends on nothing else in
the package, `model.py` depends only on a constant from `data.py`, and `evaluate.py` is pure
sklearn/matplotlib. This is an offline/batch script — there is no API layer or inference
service; the output of a run is a metrics file, three plots, and a joblib-dumped pipeline.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\activate
pip install -e ".[dev]"

python train.py                    # full loop -> reports/
python train.py --review-cost 25   # see the threshold move when false alarms cost more

pytest -q                          # 7 tests
```

## Project structure

```
src/fraud/
├── __init__.py   # public API re-exports
├── data.py       # reproducible ~2% fraud dataset with a transaction amount
├── model.py      # baseline + class-weighted + SMOTE + boosting pipelines; PR-AUC CV
├── cost.py       # CostModel, expected_cost(), optimal_threshold() — the cost model
└── evaluate.py   # threshold metrics, PR/cost/confusion plots
train.py          # the full loop in one command
tests/            # 7 pytest tests: data, cost math, metrics, models
reports/          # committed metrics.json + PNGs from a real run (model.joblib is gitignored)
```

## Key design decisions

- **PR-AUC over accuracy/ROC-AUC.** With 2% positives, accuracy is meaningless and ROC-AUC is
  optimistic for every model; PR-AUC is the metric that actually separates the candidates.
- **SMOTE lives inside the CV pipeline.** `logreg_smote` is built with `imblearn.pipeline.Pipeline`
  so resampling only ever touches training folds during cross-validation. Resampling before
  splitting leaks synthetic neighbours into the test fold and silently inflates the score — a
  classic and easy mistake this project is built to avoid. In the end, SMOTE and simple
  class-weighting perform about the same, so the simpler class-weighted model wins.
  (`src/fraud/model.py`)
- **The threshold is chosen by dollar cost, not a statistical default.** `expected_cost()`
  and `optimal_threshold()` turn a probability + a transaction amount + a fixed review cost
  into a single number to minimize, and the whole exercise is re-runnable under different cost
  assumptions via `--review-cost`. (`src/fraud/cost.py`)
- **Stratified split, always.** With ~2% positives, a plain random split can starve the test
  fold of fraud examples; `train_test_split_fraud` stratifies on `y` explicitly.
  (`src/fraud/data.py`)
- **Figures and `metrics.json` are committed, the model binary is not.** `reports/*.png` and
  `reports/metrics.json` are checked in so results render on GitHub without anyone needing to
  run training; `reports/model.joblib` is regenerable and gitignored.

## Limitations

- The dataset is **synthetic and self-admittedly more separable** than real card fraud — the
  generating process in `data.py` is documented and seeded for full reproducibility with no
  download, but a real dataset (e.g. the Kaggle ULB fraud set) would show a lower PR-AUC and
  sharper precision/recall tradeoffs. The methodology transfers; the specific numbers above do not.
- No CI is configured — the 7 tests exist but nothing runs them automatically on push or PR.
- Dependencies are unpinned (`>=` only, no lockfile), so the exact numbers in this README are
  not guaranteed to reproduce bit-for-bit against a future scikit-learn/imbalanced-learn release.
- This is a training/evaluation script, not a service: there is no inference endpoint, no
  model versioning beyond a joblib file, and no monitoring or drift detection.

## Roadmap

- [ ] Add a GitHub Actions workflow running `pytest -q` on push/PR.
- [ ] Add an optional loader for a real (user-supplied, not committed) fraud dataset behind a flag.
- [ ] Wrap the trained pipeline + chosen threshold in a small `predict(transaction)` inference function with tests.
- [ ] Pin dependency versions (or add a lockfile) matching the run that produced the committed `reports/`.

## License

MIT.
