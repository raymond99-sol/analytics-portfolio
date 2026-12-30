# Selecting RFM Customer Segmentations: Historical Clustering Criteria and Prospective Outcome Validity

Rong Zhao · Sole-authored working paper

A retailer can separate frequent buyers from occasional shoppers using past purchases. How many groups should it keep if the goal is to estimate who will buy again within 90 days?

## How I compared the groups

I studied individual customers in UCI's [Online Retail II](https://doi.org/10.24432/C5CG6D) and grocery households in dunnhumby's [The Complete Journey](https://www.dunnhumby.com/source-files/).
At each evaluation date, I used the preceding 180 days of purchases to measure recency, frequency, and monetary value (RFM).
I formed several candidate groupings with K-means. I used four criteria to assess how clearly the groups differed in their purchase histories and how stable the assignments were.

I kept group membership fixed and split the sample into five folds. For each held-out fold, I estimated each group's 90-day repurchase rate from the other four folds.
I compared the estimates with actual purchases using the Brier score, the mean squared difference between a predicted probability and the observed outcome.

## What the comparison shows

At the final evaluation in each dataset, all four historical criteria agreed on the number of groups.
In both cases, a finer grouping produced a lower Brier score. The number of groups with the lowest score differed across datasets.

This comparison required observing later purchases. It shows why agreement among historical criteria alone cannot tell a retailer which grouping will best predict repurchase.

## Related work in this repository

The [earlier four-group exercise](../project_1_retail_customer_segmentation/) describes past spending in UCI Online Retail.
The exercise uses a different dataset and does not evaluate later purchases.

[Both working papers](../README.md)
