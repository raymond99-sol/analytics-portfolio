# Results for the original bank marketing analysis

How many subscribers appear near the top of a list drawn up before calls are scheduled?
In the [development holdout](outputs/targeting_deciles.csv), the highest-ranked 1,648 contacts included 422 observed subscribers out of 928.
A random list of the same size would include about 186 subscribers on average.

This comparison describes how subscriptions were concentrated among the people the bank contacted.
The [working paper](../paper-summaries/response-models.md) also examines how the ranking changes across evaluation samples.

## Contact budgets

| Share of records selected | Records selected | Subscribers in selected records | Share of all subscribers captured |
| ---: | ---: | ---: | ---: |
| 10% | 824 | 318 | 34.3% |
| 20% | 1,648 | 422 | 45.5% |
| 30% | 2,471 | 518 | 55.8% |
| 40% | 3,295 | 595 | 64.1% |

At the 20% budget, capture was 45.5% (95% interval 42.6%–48.3%) and lift was 2.27x (2.13–2.41).
Among selected contacts, 25.6% subscribed. This rate uses the 1,648 selected records as its denominator.
The [budget table](outputs/budget_metrics.csv) reports both measures. The [intervals](outputs/bootstrap_intervals.csv) use 1,000 bootstrap samples from the same holdout.

## Sample and model selection

Removing 12 exact duplicate records from 41,188 contacts left 41,176 observations with 4,639 subscriptions.
I used 32,940 records for training and 8,236 for the random holdout. I had previously examined this holdout.

The planning model uses [ten predictors](outputs/feature_availability_audit.csv) describing the customer and prior campaign history.
I compared four models using average precision across five training folds. The tables label average precision as `PR_AUC`.
The [random forest and gradient boosting models](outputs/model_selection_summary.csv) scored 0.35298 and 0.35295, respectively.
The forest ranked first by a narrow margin. [Isotonic calibration](outputs/calibration_metrics.csv) gave the lowest Brier score in the nested training comparison.

## Holdout performance

The [calibrated forest](outputs/model_metrics.csv) achieved PR-AUC 0.339, ROC-AUC 0.706 and Brier score 0.087.
Its capture rate at the 20% budget exceeded the uncalibrated boosting model's rate by 0.6 percentage points.
The [paired 95% interval](outputs/model_pairwise_bootstrap.csv) ranged from −1.2 to 2.0 percentage points and included zero.

The [planning model](outputs/information_set_comparison.csv) uses fewer predictors than a model that also knows the scheduled contact details and economic conditions.
For that richer model, adding call duration increased [average precision](outputs/leakage_audit.csv) from 0.485 to 0.651.
The bank cannot observe call duration when it chooses whom to call.

## Interpretation

The records do not identify individual customers reliably or provide complete contact dates.
Repeated customers may therefore appear on both sides of the split.
[Retaining the duplicate rows](outputs/duplicate_sensitivity.csv) changed holdout average precision by about 0.010.
These data cannot establish what customers would have done without a call.

[Guide to the saved outputs and earlier figures](outputs/) · [Methods and limitations](RESEARCH_BRIEF.md) · [Earlier bank analysis](README.md)
