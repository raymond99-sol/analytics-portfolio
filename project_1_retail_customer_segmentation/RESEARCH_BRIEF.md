# How the earlier retail exercise formed four groups

This [exercise](README.md) describes past purchases in UCI Online Retail.
The [working paper](../paper-summaries/customer-segmentation.md) extends the observation period with Online Retail II and evaluates repurchase probabilities in both Online Retail II and The Complete Journey.

## Which transactions counted

I excluded cancellations, transactions without customer identifiers, and lines with nonpositive quantities or prices.
The cleaned records covered 18,532 orders by 4,338 customers.
I measured recency, frequency, and monetary value for each customer, then applied a log transformation and standardized each measure.

## Why four groups appear in the notebook

I compared K-means solutions with two to eight groups.
The silhouette score, a measure of separation between groups, peaked at 0.433 for two groups.
The four-group solution scored 0.336. I kept it to describe a wider range of purchase patterns.

I repeated the four-group analysis with 25 random seeds.
The mean adjusted Rand index of 0.952 indicates that assignments were similar across runs.
That check measures sensitivity to initialization. It says nothing about how accurately the groups predict later purchases.

[Cluster diagnostics](outputs/cluster_diagnostics.csv) · [Stability checks](outputs/cluster_stability.csv)
