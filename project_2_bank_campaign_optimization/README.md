# Earlier bank marketing analysis

This directory documents the original random holdout analysis of term deposit subscriptions.
The [working paper on response models](../paper-summaries/response-models.md) also evaluates the last fifth of the source records.
It repeats the random comparison under the same fitting and calibration procedure as the ordered comparison.
Those two additional analyses fall outside the scope of this code.

## What the model could use

I ranked contact records using customer attributes and prior campaign history.
I evaluated scheduled contact details and economic conditions separately.
The comparison with call duration shows how information that becomes available during a call can inflate apparent performance.

## How to read the results

In the original random holdout, the top 20% of records captured 422 of the 928 observed subscribers (45.5%).
I had examined this holdout in earlier analyses. It provides a development benchmark.
The comparison cannot show how many additional subscriptions calls generated.

## Materials for this analysis

- [Analysis script](analysis.py), [notebook](bank_campaign_optimization.ipynb), and [SQL queries](sql/campaign_analysis.sql)
- [Predictor availability](outputs/feature_availability_audit.csv), [information sets](outputs/information_set_comparison.csv), and [results by contact budget](outputs/budget_metrics.csv)
- [Methods and limitations](RESEARCH_BRIEF.md), [results for the original holdout](PAPER_RESULTS.md), and [reproduction instructions](REPRODUCIBILITY.md)
- [Guide to the saved tables and earlier figures](outputs/)

S. Moro, P. Rita, and P. Cortez (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Both working papers](../README.md)
