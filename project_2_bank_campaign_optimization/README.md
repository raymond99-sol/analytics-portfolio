# Earlier bank marketing analysis

This directory documents the random holdout analysis of term deposit subscriptions.
The [working paper on response models](../paper-summaries/response-models.md) also evaluates records in source-file order.
The code here does not reproduce those additional tests.

## What the model could use

I ranked contact records using customer attributes and prior campaign history.
I evaluated scheduled contact details and economic conditions separately.
The comparison with call duration shows how information that becomes available during a call can inflate apparent performance.

## How to read the results

In the random holdout, the highest-ranked 20% of records accounted for 45.5% of observed subscriptions under the planning model.
I had examined this holdout in earlier analyses. It provides a development benchmark.
The comparison cannot show how many additional subscriptions calls generated.

## Materials for this analysis

- [Analysis script](analysis.py), [notebook](bank_campaign_optimization.ipynb), and [SQL queries](sql/campaign_analysis.sql)
- [Predictor availability](outputs/feature_availability_audit.csv), [information sets](outputs/information_set_comparison.csv), and [results by contact budget](outputs/budget_metrics.csv)
- [Methods and limitations](RESEARCH_BRIEF.md) and [instructions for reproducing the random holdout analysis](REPRODUCIBILITY.md)

S. Moro, P. Rita, and P. Cortez (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Both working papers](../README.md)
