# Rong Zhao · Quantitative marketing

I study how well past purchases and campaign records predict customer behavior.

## Sole-authored working papers

### [Selecting RFM Customer Segmentations: Historical Clustering Criteria and Prospective Outcome Validity](paper-summaries/customer-segmentation.md)

Do the groups that best describe past purchases also give the most accurate estimates of who will buy again?
I held segment membership fixed and evaluated repurchase probabilities over the next 90 days.
At the final evaluation in each dataset, the historical criteria agreed on a grouping. A finer grouping gave more accurate estimates in both datasets.

### [Decision Time Information and the Validity of Response Models for Constrained Marketing](paper-summaries/response-models.md)

If a bank can call only one in five customers, how well can it identify likely term deposit subscribers?
Call duration improves apparent accuracy, but the bank cannot know it before dialing.
I ranked contact records using customer attributes and prior campaign history.
The top fifth of the ranking captured a smaller share of subscribers in the final block of the source file than in a random holdout.

## Earlier analyses

The notebooks document earlier analyses. Neither is a replication package for the corresponding paper.

- [Retail segmentation](project_1_retail_customer_segmentation/) describes four customer groups (K = 4) in UCI Online Retail. It does not evaluate later purchases.
- [Bank marketing](project_2_bank_campaign_optimization/) covers the random holdout. The working paper also evaluates records in source-file order.
