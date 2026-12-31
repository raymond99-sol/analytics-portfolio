# Reproducing the earlier bank analysis

These instructions cover the [original random holdout](README.md).
The [working paper](../paper-summaries/response-models.md) adds a comparison in source-file order and a matched random comparison. The code here covers only the earlier analysis.

## Check the saved results without refitting

Use a fresh copy of the repository. Run the commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r project_2_bank_campaign_optimization/requirements.txt
python project_2_bank_campaign_optimization/validate_outputs.py --saved
```

In Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

The validator checks the saved tables against one another, the [summary](outputs/summary.json) and the [results note](PAPER_RESULTS.md).
It checks the source file's SHA-256 digest if the file is present. Without a download, this step checks internal consistency only.

## Refit from the UCI source

Use the same environment. A rerun replaces the tables and charts under `outputs/` and writes a local `outputs/holdout_summary.md`.
It leaves the results note and other project documentation unchanged.

```bash
python download_data.py --project bank
python project_2_bank_campaign_optimization/analysis.py
python project_2_bank_campaign_optimization/validate_outputs.py
```

The default check requires `data/bank-additional-full.csv` in the bank directory. The expected SHA-256 digest is `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.
The file contains 41,188 rows. Removing 12 exact duplicates leaves 41,176 records.

The analysis uses seed 42 and a stratified random split with 80% of records for training.
It uses five folds for model selection, three inner folds for calibration and 1,000 bootstrap samples for paired comparisons.
Each pair of models uses the same holdout records within each bootstrap sample.

The [saved summary](outputs/summary.json) lists the software versions that produced the original estimates.
Other environments may yield small numerical differences. The default validator checks the results of the local run independently of the original note.

## Read the supporting files

The [guide to the saved outputs](outputs/) distinguishes the 18 CSV files and five charts produced by the analysis from three earlier descriptive tables and two earlier figures.
To check the descriptive tables in SQLite, load the source with a semicolon delimiter, drop exact duplicate rows, and set `subscribed` to 1 when `y` is `yes` and 0 otherwise.
Save those rows as `campaign` and run [queries 2–4](sql/campaign_analysis.sql).

## Run the notebook

The notebook runs the same analysis and refreshes the same files. From the repository root, after downloading the data, run the following commands.

```bash
cd project_2_bank_campaign_optimization
python -m jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=1200 bank_campaign_optimization.ipynb
python validate_outputs.py
```

[Methods and limitations](RESEARCH_BRIEF.md) · [Earlier bank analysis](README.md)
