# Bank marketing tables

The [analysis script](../analysis.py) writes 18 CSV tables, [summary.json](summary.json) and five [charts](charts/).
They describe the random holdout. The [working paper](../../paper-summaries/response-models.md) also compares rankings across evaluation samples.

| Question | Where to look |
| --- | --- |
| Which predictors were available at the planning stage? | [Feature definitions](feature_availability_audit.csv) and [comparisons across information sets](information_set_comparison.csv) |
| How did I choose and calibrate the model? | [Training folds](cross_validation_folds.csv), [model selection](model_selection_summary.csv) and [calibration](calibration_metrics.csv) |
| How many subscribers appear among the highest-ranked contacts? | [Contact budgets](budget_metrics.csv), [deciles](targeting_deciles.csv) and [bootstrap intervals](bootstrap_intervals.csv) |
| How uncertain are the comparisons? | Paired differences across [models](model_pairwise_bootstrap.csv) and [information sets](information_set_pairwise_bootstrap.csv) |

## Earlier descriptive tables

The tables by [prior outcome](conversion_by_previous_outcome.csv), [job](conversion_by_job.csv) and [contact channel](conversion_by_contact.csv) describe the full sample after duplicate removal.
Queries 2–4 in [campaign_analysis.sql](../sql/campaign_analysis.sql) reproduce them. They use the 41,176 contact records before the train–holdout split.
The job table includes only categories with at least 500 records.

The [current logistic coefficients](logistic_coefficients.csv) use the ten planning variables.
The [chart guide](charts/) distinguishes an older coefficient plot that used a broader set of predictors.

[Results for the random holdout](../PAPER_RESULTS.md) · [Reproduction instructions](../REPRODUCIBILITY.md)
