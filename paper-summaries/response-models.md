# Decision Time Information and the Validity of Response Models for Constrained Marketing

Rong Zhao · Sole-authored working paper

A bank has enough capacity to call one in five potential customers. Which records would a response model rank highest when the bank draws up the list?

## What the bank knows when it chooses whom to call

I used the [UCI Bank Marketing](https://doi.org/10.24432/C5K306) records for a Portuguese bank's term deposit campaigns.
The planning model uses customer attributes and prior campaign history.
Adding call duration makes the ranking look more accurate. The bank cannot use that information when it decides whom to call.

## How I evaluated the ranking

For each test sample, I asked what fraction of all observed subscriptions came from the top 20% of ranked records.
I compared a random holdout with the final fifth of the source file. The planning model captured a smaller share of subscriptions in the latter sample.
The gap persisted when I matched the fitting and calibration procedures.

The file lacks complete dates for individual contacts, so the ordered comparison tests sensitivity to record order.
It cannot establish how the model would perform in a future campaign.
The analysis measures how well the model identifies likely subscribers. It does not estimate how many additional subscriptions a call caused.

## Related work in this repository

The [earlier bank analysis](../project_2_bank_campaign_optimization/) documents the random holdout and the comparison of predictors available at different stages.
It does not reproduce the paper's tests in source-file order.

[Both working papers](../README.md)
