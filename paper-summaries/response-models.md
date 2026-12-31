# Decision Time Information and the Validity of Response Models for Constrained Marketing

Rong Zhao · Sole-authored working paper

A bank can call only a fifth of the people on its list. How well can a model identify likely term deposit subscribers using information the bank has when it chooses whom to call?

## What the bank knows when it draws up the list

I used [UCI Bank Marketing](https://doi.org/10.24432/C5K306) records from a Portuguese bank.
The planning model uses customer attributes and prior campaign history.
I examined scheduled contact details and economic conditions separately.
Adding call duration improves the apparent ranking, but the bank cannot observe it before dialing.

## How I evaluated the ranking

In each test sample, I counted how many observed subscribers appeared in the top 20% of ranked records.
I divided that count by the total number of subscribers in the sample.
The planning model captured a smaller share when I evaluated it on the final fifth of the source file than on a random holdout.

Those comparisons also differed in how I fit and calibrated the model.
I repeated the random comparison using the same fitting and calibration procedure as in the ordered comparison.
The gap persisted. Changing the procedure alone could not explain it.

The file lacks complete contact dates. The ordered comparison shows sensitivity to how the sample was split, but it cannot establish performance in a future campaign.
The records also cannot show who would have subscribed without a call.

## How the earlier analysis relates to this study

In the [earlier random holdout](../project_2_bank_campaign_optimization/), the top fifth included 422 of 928 observed subscribers (45.5%).
The paper adds the comparison in source-file order and the matched random comparison. The public code covers only the original analysis.

[Both working papers](../README.md)
