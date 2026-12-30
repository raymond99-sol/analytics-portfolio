# Decision Time Information and the Validity of Response Models for Constrained Marketing

Rong Zhao · Sole-authored working paper

A bank has enough capacity to call one in five potential customers. Which records would a response model rank highest when the bank draws up the list?

## What the bank knows when it chooses whom to call

I used the [UCI Bank Marketing](https://doi.org/10.24432/C5K306) records for a Portuguese bank's term deposit campaigns.
The planning model uses customer attributes and prior campaign history.
Adding call duration makes the ranking look more accurate. The bank cannot use that information when it decides whom to call.

## How I evaluated the ranking

Within each test sample, I measured the share of all observed subscribers in the top 20% of ranked records.
The planning model captured a smaller share in the final fifth of the source file than in the original random holdout.

The two analyses also differed in how I fit and calibrated the model.
I repeated the random comparison with the fitting and calibration procedure I used for the source-order analysis.
The gap persisted, so the change in procedure alone could not explain it.

The file lacks complete dates for individual contacts, so the ordered comparison tests sensitivity to record order.
It cannot establish how the model would perform in a future campaign.
The analysis measures how well the model identifies likely subscribers. It does not estimate how many additional subscriptions a call caused.

## Related work in this repository

The [earlier bank analysis](../project_2_bank_campaign_optimization/) reports 45.5% capture in the original random holdout.
The paper adds the source-order evaluation and the matched random comparison. The public code covers only the original analysis.

[Both working papers](../README.md)
