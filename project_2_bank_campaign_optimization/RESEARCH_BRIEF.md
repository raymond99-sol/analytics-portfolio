# How the earlier bank analysis evaluated response models

This note covers the [random holdout analysis](README.md).
The [working paper](../paper-summaries/response-models.md) also examines sensitivity to the order of the records.

## Constructing the list

The planning model used customer attributes and previous campaign history.
I evaluated other scenarios separately because the bank may know the contact channel and day only after scheduling.
Call duration entered one comparison to measure how much using information from the call itself could inflate apparent accuracy.

## Evaluating the ranking

I compared models on five training folds using the area under the precision-recall curve.
I selected a calibration method by comparing Brier scores on predictions within the training sample.
The [budget table](outputs/budget_metrics.csv) reports the share of all observed subscriptions that each fraction of the ranked list captured in the random holdout.

The records lack stable customer identifiers and complete contact dates.
A customer may appear on both sides of a random split.
These data also provide no comparison with what the same customers would have done without a call.
