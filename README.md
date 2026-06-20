# Fraud Detection — Imbalanced Classification with Cost-Based Thresholds

> **AI Engineer Roadmap — Project 1.2**
> *Teaches: evaluation metrics that actually matter, resampling, threshold tuning.*
> *Done when: you can argue for a specific decision threshold based on business cost, not a default.*

A fraud classifier on a severely imbalanced dataset (~2% fraud). The project is
built around the thing that separates a real practitioner from a tutorial: it
**doesn't trust accuracy, and it doesn't trust the default 0.5 threshold**.
Instead it selects the operating point that minimises **expected dollar cost**.

```bash
python -m venv .venv && source .venv/bin/activate   # Win: .\.venv\Scripts\activate
pip install -e ".[dev]"
python train.py                  # full loop -> reports/
python train.py --review-cost 25 # see the threshold move when false alarms cost more
pytest -q                        # 7 tests
```

---

## The accuracy trap

A model that predicts "never fraud" achieves **98% accuracy** on this data — and
catches **zero** fraud. That's why we never rank models by accuracy here:

| Model | PR-AUC | ROC-AUC |
| --- | ---: | ---: |
| `baseline` (predict majority) | 0.020 | 0.500 |
| **`logreg`** (class-weighted) | **0.952** | 0.993 |
| `logreg_smote` (SMOTE resampling) | 0.950 | 0.993 |
| `gbr` (class-weighted boosting) | 0.950 | 0.993 |

**PR-AUC** (average precision) is the headline metric: with 2% positives, a
random classifier scores 0.02, so PR-AUC measures real skill on the rare class.
ROC-AUC looks impressive for everything and hides the difficulty — another trap.

> **Resampling note:** SMOTE is applied *inside* an `imblearn` pipeline so it
> only ever sees training folds during cross-validation. Resampling before
> splitting leaks synthetic neighbours into the test fold and inflates the score —
> a classic and silent mistake. Here SMOTE and simple class-weighting perform
> about the same, so the simpler class-weighted model wins.

---

## Choosing the threshold by business cost (the main event)

The model outputs a probability; turning it into an action needs a threshold.
We define the cost explicitly:

- **Missed fraud (false negative):** lose the transaction **amount**.
- **False alarm (false positive):** pay a fixed **review cost** (analyst time +
  customer friction), default $5.
- Correct decisions cost nothing.

Sweeping the threshold over expected total cost on the test set:

![Cost vs threshold](reports/cost_curve.png)

| Strategy | Threshold | Precision | Recall | Expected cost |
| --- | ---: | ---: | ---: | ---: |
| Flag nothing | — | — | 0% | **$22,105** (all fraud lost) |
| Naive default | 0.500 | 0.525 | 0.973 | $799 |
| **Cost-optimal** | **0.834** | **0.786** | 0.953 | **$543** |

**The argument:** raising the threshold from 0.5 to 0.834 sacrifices a tiny bit
of recall (0.973 → 0.953, i.e. a few more missed frauds) to cut false alarms by
~70% (132 → 39). Because most false alarms were cheap to avoid and the extra
missed frauds were small-amount, total cost drops **32% ($256)**. That is a
defensible, dollar-denominated reason for the threshold — exactly the project's
"Done when" goal.

The optimum **moves with the cost assumptions**: run `--review-cost 25` and the
threshold rises further (false alarms now hurt more, so the model becomes more
conservative). The threshold is a business lever, not a constant.

### Confusion matrix at the chosen threshold

![Confusion matrix](reports/confusion.png)

![Precision-Recall curve](reports/pr_curve.png)

---

## How it's built

```
src/fraud/
├── data.py       # reproducible ~2% fraud dataset with a transaction amount
├── model.py      # baseline + class-weighted + SMOTE + boosting; PR-AUC CV
├── cost.py       # expected_cost() and optimal_threshold() — the cost model
└── evaluate.py   # threshold metrics, PR/cost/confusion plots
train.py          # full loop in one command
tests/            # 7 pytest tests (data, cost math, metrics, models)
```

## A note on honesty

The dataset is synthetic with a documented generating process, so it is more
*separable* than real card fraud (real PR-AUC would be lower and the tradeoffs
sharper). The synthetic data keeps the project fully reproducible with no
download; the **methodology** — PR-AUC over accuracy, leak-free resampling, and
cost-based thresholding — is exactly what transfers to a real dataset.

## License

MIT.
