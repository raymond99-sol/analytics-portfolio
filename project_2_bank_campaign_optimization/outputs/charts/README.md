# Bank marketing figures

The [random holdout analysis](../../README.md) produces five figures showing [model selection](model_validation.png), [cumulative gains](cumulative_gains.png), [calibration](calibration_curve.png), [predictor timing](information_set_and_leakage.png) and [permutation importance](permutation_importance.png).

## Two figures from an earlier analysis

- The [coefficient plot](logistic_coefficients.png) shows an earlier model that included contact timing and economic variables. Its [original coefficients](https://github.com/raymond99-sol/analytics-portfolio/blob/3df370eda3880e757ecb0c67eea8fc1ee8ab4e5d/project_2_bank_campaign_optimization/outputs/logistic_coefficients.csv) differ from the [coefficients for the ten planning variables](../logistic_coefficients.csv).
- The [chart of subscription rates by prior outcome](conversion_by_previous_outcome.png) summarizes all 41,176 records after duplicate removal. The [underlying counts](../conversion_by_previous_outcome.csv) include both training and holdout records.

[Guide to the tables](../README.md)
