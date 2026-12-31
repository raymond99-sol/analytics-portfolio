# Checks for the earlier analyses

The checks below cover the [four-group retail exercise](project_1_retail_customer_segmentation/) and the [random holdout bank analysis](project_2_bank_campaign_optimization/).
The [working papers](README.md) address additional questions.

## Check the saved tables

From the repository root, in an environment with pandas and NumPy installed, run both validators.

```bash
python project_1_retail_customer_segmentation/validate_outputs.py
python project_2_bank_campaign_optimization/validate_outputs.py --saved
```

These checks compare the saved tables and summaries without refitting either analysis.
To repeat the calculations from the source data, follow the [retail instructions](project_1_retail_customer_segmentation/REPRODUCIBILITY.md) or the [bank instructions](project_2_bank_campaign_optimization/REPRODUCIBILITY.md).

## Retail segmentation

The [four groups](project_1_retail_customer_segmentation/outputs/segment_summary.csv) account for 4,338 customers and £8,911,407.90 in cleaned revenue.
I excluded cancellations, lines without customer identifiers and lines with nonpositive prices or quantities.
The final month ends on December 9, 2011.

The [silhouette score](project_1_retail_customer_segmentation/outputs/cluster_diagnostics.csv) peaked at two groups. The four-group solution scored 0.336.
Across 25 seeds, the [adjusted Rand index](project_1_retail_customer_segmentation/outputs/cluster_stability.csv) averaged 0.952, with a minimum of 0.915.
These checks describe how the groups fit past purchases and how sensitive they are to initialization.

## Bank response ranking

The [predictor audit](project_2_bank_campaign_optimization/outputs/feature_availability_audit.csv) identifies ten variables available at the planning stage.
The analysis excludes call duration and the current campaign count from that model.
I used training folds to compare four models and to select a calibration method.

The [holdout](project_2_bank_campaign_optimization/outputs/targeting_deciles.csv) contains 8,236 records and 928 observed subscribers.
The [budget table](project_2_bank_campaign_optimization/outputs/budget_metrics.csv) reports the number of contacts, subscribers and share captured at each budget.
The [bootstrap intervals](project_2_bank_campaign_optimization/outputs/bootstrap_intervals.csv) summarize variation across 1,000 resamples of this previously examined holdout.

Both analyses use observational records. Neither estimates the effect of a marketing intervention.
