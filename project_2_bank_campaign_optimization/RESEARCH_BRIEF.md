# How the earlier bank analysis evaluated response models

The [original analysis](README.md) asks how well a bank can rank likely subscribers before it schedules calls.
The [working paper](../paper-summaries/response-models.md) also examines how that ranking changes across evaluation samples.

## What the bank knows when it draws up the list

I checked the [timing of each predictor](outputs/feature_availability_audit.csv) against the UCI data dictionary.
The planning model uses seven customer attributes and three measures of prior campaign history.
I evaluated contact details and economic conditions in [separate comparisons](outputs/information_set_comparison.csv).

The recorded number of campaign contacts includes the current call.
I excluded that count from the planning model and tested the number of earlier contacts separately.
I added call duration to one model to measure how much using information from the call itself could inflate apparent performance.

## How I compared models

I removed 12 exact duplicates and split the remaining 41,176 records into training and holdout samples.
I compared four models on five training folds using average precision.
Within the training data, I compared calibration methods using the Brier score.

For each contact budget, I measured what share of all holdout subscribers appeared in the [top-ranked records](outputs/budget_metrics.csv).
I used the same 1,000 bootstrap samples for each pair of models to compare them on the same records.
I also checked the [effect of retaining duplicate records](outputs/duplicate_sensitivity.csv).

## What the results can establish

I had already examined this random holdout. It provides a development benchmark.
The records lack stable customer identifiers, so the same customer may appear on both sides of the split.
Incomplete dates also limit what the records can tell us about future campaigns.

The analysis identifies likely subscribers among people the bank contacted.
It cannot tell us who would have subscribed without a call or how much profit a call generated.

[Results for the original random holdout](PAPER_RESULTS.md)
