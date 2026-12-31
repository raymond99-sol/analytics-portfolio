# Selecting RFM Customer Segmentations: Historical Clustering Criteria and Prospective Outcome Validity

Rong Zhao · Sole-authored working paper

A retailer can separate frequent buyers from occasional shoppers using past purchases. How many groups should it keep if it wants to distinguish customers by their likelihood of buying again within 90 days?

## How I compared the groups

I studied individual customers in UCI's [Online Retail II](https://doi.org/10.24432/C5CG6D) and grocery households in dunnhumby's [The Complete Journey](https://www.dunnhumby.com/source-files/).
At each evaluation date, I used the previous 180 days of purchases to measure recency, frequency and monetary value (RFM).
I used K-means to form several candidate groupings. Four criteria assessed the separation and stability of the groups using purchase histories alone.

For each candidate, I held group membership fixed and split the customers or households into five folds.
For each held-out fold, I estimated each group's 90-day repurchase rate using the other four folds.
I scored those probabilities against actual purchases using the Brier score, the mean squared difference between a predicted probability and a binary outcome.

## What the comparison shows

At the final evaluation in each dataset, all four historical criteria agreed on the number of groups.
In both cases, a finer grouping produced a lower Brier score. The number of groups with the lowest score differed across datasets.

I needed later purchases to estimate the group rates. The comparison therefore measures how well existing groups distinguished subsequent behavior.
The estimates were unavailable on the day the retailer formed the groups. I did not test how well the procedure would assign new customers.

## How the earlier exercise relates to this study

The [earlier exercise](../project_1_retail_customer_segmentation/) describes four groups in [Online Retail](https://doi.org/10.24432/C5BW33).
Those transactions also appear in the second year of Online Retail II.
The paper uses the longer purchase history to evaluate 90-day repurchase probabilities and repeats the comparison in a separate grocery dataset, The Complete Journey.

[Both working papers](../README.md)
