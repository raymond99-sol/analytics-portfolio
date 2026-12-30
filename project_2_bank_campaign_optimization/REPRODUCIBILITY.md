# Reproducing the earlier bank analysis

These instructions cover the [original random holdout](README.md).
The [working paper](../paper-summaries/response-models.md) adds a source-order evaluation and a matched random comparison. Those analyses are outside the scope of this code.

## Prepare the source data

Run the commands from the repository root in a fresh working copy.
The analysis writes local results and can overwrite the saved output tables.

```bash
python download_data.py --project bank
python -m pip install -r project_2_bank_campaign_optimization/requirements.txt
```

The source file is `project_2_bank_campaign_optimization/data/bank-additional-full.csv`.
It contains 41,188 rows. Removing 12 exact duplicates leaves 41,176 records.

The validation script checks the SHA-256 digest against `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.

## Run and validate the analysis

Run the analysis before the validator. The analysis generates a results summary that the validator checks.

```bash
python project_2_bank_campaign_optimization/analysis.py
python project_2_bank_campaign_optimization/validate_outputs.py
```

The analysis uses seed 42 and a stratified random split with 80% of records for training.
It uses five folds for model selection, three nested folds for calibration selection, and 1,000 paired bootstrap samples.
Each comparison uses the same holdout records within each bootstrap sample.

[The original environment](outputs/summary.json) lists the software versions used to produce the saved results.
The requirements file sets minimum versions. Numerical results can vary across environments.
See the [methods and limitations](RESEARCH_BRIEF.md) for details on predictor timing and prior use of the holdout.

## Run the notebook

Run these commands from the repository root. The notebook calls the same analysis function and updates the local results.

```bash
cd project_2_bank_campaign_optimization
python -m jupyter nbconvert --execute --to notebook --inplace bank_campaign_optimization.ipynb
```
