# Machine-Learning-and-Neural-Network-Practice

This project provides a small end-to-end data science workflow for CSV datasets:

- removes duplicate rows and rows with missing target values
- removes empty feature columns and imputes missing feature values
- creates a Markdown data-cleaning and model-performance report
- trains a Random Forest classification or regression model

## Setup

Use Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
```

## Run

Provide a CSV file and the name of the column to predict:

```bash
python data_science.py data.csv --target target_column
```

The workflow infers classification for non-numeric targets and numeric targets
with at most 20 distinct values; other numeric targets use regression. Select a
task explicitly when that heuristic does not fit the dataset:

```bash
python data_science.py data.csv --target target_column --task regression
```

By default, the outputs are written to `output/`. Use `--output-dir` to choose
another directory. The workflow produces:

- `cleaned_data.csv` — rows with duplicates and missing targets removed,
  empty feature columns removed, and remaining feature values imputed using
  their median (numeric) or most frequent value (categorical)
- `report.md` — cleaning summary, dataset overview, and held-out test metrics
- `model.joblib` — the fitted preprocessing and Random Forest pipeline

The model uses a reproducible 80/20 train/test split. Missing values are
imputed as part of the model pipeline, so its imputation values are learned
from the training set only.
