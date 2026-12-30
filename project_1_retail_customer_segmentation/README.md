# Earlier retail exercise

This notebook describes four groups of customers in UCI Online Retail.
The [working paper on customer segmentation](../paper-summaries/customer-segmentation.md) uses Online Retail II and The Complete Journey to evaluate 90-day repurchase probabilities.
The notebook does not reproduce that study.

## How spending varied across groups

I grouped 4,338 customers by the recency, frequency, and monetary value of their purchases.
The two-group solution had the highest silhouette score.
I kept four groups (K = 4) in this exercise to describe distinct purchase patterns.

The group labeled "Champions" accounted for 16.6% of customers and 64.9% of revenue after cleaning.
These figures describe purchases in the period used to form the groups.
The exercise does not test whether a retention campaign would change later spending.

## Materials for this exercise

- [Analysis notebook](retail_customer_segmentation.ipynb) and [SQL queries](sql/customer_analysis.sql)
- [Segment totals](outputs/segment_summary.csv), [cluster diagnostics](outputs/cluster_diagnostics.csv), and [stability checks](outputs/cluster_stability.csv)
- [Methods and limitations](RESEARCH_BRIEF.md) and [instructions for reproducing the exercise](REPRODUCIBILITY.md)

Daqing Chen (2015). [Online Retail](https://doi.org/10.24432/C5BW33). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Both working papers](../README.md)
