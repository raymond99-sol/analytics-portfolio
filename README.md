# Rong Zhao | Selected Research

I study how to evaluate predictions of customer behavior. My two working papers in quantitative marketing examine whether customer groups distinguish later purchases and how a bank can rank likely subscribers using information available before it calls.

## Sole-authored working papers

### [Selecting RFM Customer Segmentations: Historical Clustering Criteria and Prospective Outcome Validity](paper-summaries/customer-segmentation.md)

Do the groups that best describe past purchases also yield the most accurate estimates of 90-day repurchase probabilities?

I formed customer groups from purchase histories and kept membership fixed while evaluating later purchases.
At the final evaluation in each of two datasets, four clustering criteria agreed on the number of groups.
In both cases, a finer grouping gave more accurate estimates.

### [Decision Time Information and the Validity of Response Models for Constrained Marketing](paper-summaries/response-models.md)

If a bank can call only one in five people on a list, how well can it identify likely term deposit subscribers?

Call duration improves apparent accuracy, but the bank cannot know it before dialing.
I ranked records using customer attributes and prior campaign history.
The top fifth captured a smaller share of subscribers in the final block of the source file than in a random holdout.
The gap persisted when I used the same fitting and calibration procedures in both comparisons.

## Earlier analyses and code

The code and notebooks document the earlier analyses only. The links above lead to summaries of the later studies.

- [Retail segmentation](project_1_retail_customer_segmentation/) describes four groups (K = 4) in Online Retail. The paper uses a longer history from the same retailer and a separate grocery dataset.
- [Bank marketing](project_2_bank_campaign_optimization/) evaluates a random holdout. The paper also tests how the ranking changes when the evaluation follows the order of the source records.

[How to check the saved results](VALIDATION_REPORT.md)
