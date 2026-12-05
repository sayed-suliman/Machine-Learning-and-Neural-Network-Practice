import argparse
import math
from pathlib import Path

import joblib
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def infer_task(target: pd.Series) -> str:
    if not is_numeric_dtype(target) or target.nunique() <= 20:
        return "classification"
    return "regression"


def clean_data(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
    if target not in data.columns:
        raise ValueError(f"Target column {target!r} was not found in the CSV.")

    original_rows = len(data)
    duplicate_rows = int(data.duplicated().sum())
    cleaned = data.drop_duplicates().copy()
    missing_target_rows = int(cleaned[target].isna().sum())
    cleaned = cleaned.dropna(subset=[target]).copy()

    empty_columns = [
        column
        for column in cleaned.columns
        if column != target and cleaned[column].isna().all()
    ]
    cleaned = cleaned.drop(columns=empty_columns)
    feature_columns = [column for column in cleaned.columns if column != target]
    if not feature_columns:
        raise ValueError("The dataset must contain at least one feature column.")
    if cleaned[target].nunique() < 2:
        raise ValueError("The target column must contain at least two distinct values.")

    imputed_values = sum(int(cleaned[column].isna().sum()) for column in feature_columns)

    summary = {
        "original_rows": original_rows,
        "duplicate_rows_removed": duplicate_rows,
        "missing_target_rows_removed": missing_target_rows,
        "empty_columns_removed": empty_columns,
        "feature_values_imputed": imputed_values,
    }
    return cleaned, summary


def impute_features(data: pd.DataFrame, target: str) -> pd.DataFrame:
    cleaned = data.copy()
    for column in cleaned.columns:
        if column == target or not cleaned[column].isna().any():
            continue
        if is_numeric_dtype(cleaned[column]):
            fill_value = cleaned[column].median()
        else:
            fill_value = cleaned[column].mode(dropna=True).iloc[0]
        cleaned[column] = cleaned[column].fillna(fill_value)
    return cleaned


def build_pipeline(data: pd.DataFrame, target: str, task: str) -> Pipeline:
    feature_columns = [column for column in data.columns if column != target]
    numeric_columns = [
        column for column in feature_columns if is_numeric_dtype(data[column])
    ]
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median"), numeric_columns)
        )
    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    estimator = (
        RandomForestClassifier(n_estimators=200, random_state=42)
        if task == "classification"
        else RandomForestRegressor(n_estimators=200, random_state=42)
    )
    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers)),
            ("model", estimator),
        ]
    )


def create_report(
    input_path: Path,
    data: pd.DataFrame,
    target: str,
    task: str,
    summary: dict,
    metrics: dict,
    train_rows: int,
    test_rows: int,
) -> str:
    lines = [
        "# Data Science Report",
        "",
        f"- **Input:** `{input_path}`",
        f"- **Rows before cleaning:** {summary['original_rows']}",
        f"- **Rows after cleaning:** {len(data)}",
        f"- **Target:** `{target}`",
        f"- **Task:** {task}",
        f"- **Features used:** {len(data.columns) - 1}",
        "",
        "## Data cleaning",
        "",
        f"- Duplicate rows removed: {summary['duplicate_rows_removed']}",
        f"- Rows with a missing target removed: {summary['missing_target_rows_removed']}",
        f"- Entirely empty feature columns removed: "
        f"{', '.join(summary['empty_columns_removed']) or 'none'}",
        f"- Missing feature values imputed: {summary['feature_values_imputed']}",
        "",
        "## Model",
        "",
        f"- Model: Random Forest ({task})",
        f"- Training rows: {train_rows}",
        f"- Test rows: {test_rows}",
        "",
        "## Test metrics",
        "",
    ]
    lines.extend(f"- **{name}:** {value}" for name, value in metrics.items())
    lines.extend(
        [
            "",
            "## Cleaned dataset",
            "",
            "| Column | Type | Missing values |",
            "| --- | --- | ---: |",
        ]
    )
    lines.extend(
        f"| {column} | {data[column].dtype} | {data[column].isna().sum()} |"
        for column in data.columns
    )
    return "\n".join(lines) + "\n"


def run_workflow(
    input_path: Path,
    target: str,
    output_dir: Path,
    task: str = "auto",
) -> dict:
    data = pd.read_csv(input_path)
    cleaned, summary = clean_data(data, target)
    selected_task = infer_task(cleaned[target]) if task == "auto" else task

    features = cleaned.drop(columns=[target])
    labels = cleaned[target]
    test_size = 0.2
    test_rows = math.ceil(len(cleaned) * test_size)
    train_rows = len(cleaned) - test_rows
    if train_rows < 1 or test_rows < 1:
        raise ValueError("At least two rows are required to train and test a model.")

    stratify = None
    if selected_task == "classification":
        class_counts = labels.value_counts()
        if (
            class_counts.min() >= 2
            and test_rows >= len(class_counts)
            and train_rows >= len(class_counts)
        ):
            stratify = labels

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )
    model = build_pipeline(cleaned, target, selected_task)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    if selected_task == "classification":
        metrics = {"Accuracy": f"{accuracy_score(y_test, predictions):.4f}"}
    else:
        metrics = {
            "Mean absolute error": f"{mean_absolute_error(y_test, predictions):.4f}",
            "R²": (
                f"{r2_score(y_test, predictions):.4f}"
                if len(y_test) > 1
                else "not available (the test set contains one row)"
            ),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_path = output_dir / "cleaned_data.csv"
    report_path = output_dir / "report.md"
    model_path = output_dir / "model.joblib"
    export_data = impute_features(cleaned, target)
    export_data.to_csv(cleaned_path, index=False)
    report_path.write_text(
        create_report(
            input_path,
            export_data,
            target,
            selected_task,
            summary,
            metrics,
            len(x_train),
            len(x_test),
        ),
        encoding="utf-8",
    )
    joblib.dump(model, model_path)
    return {
        "cleaned_data": cleaned_path,
        "report": report_path,
        "model": model_path,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean a CSV dataset, generate a report, and train a baseline model."
    )
    parser.add_argument("csv_file", type=Path, help="Path to the input CSV file")
    parser.add_argument("--target", required=True, help="Target column to predict")
    parser.add_argument(
        "--task",
        choices=("auto", "classification", "regression"),
        default="auto",
        help="ML task; auto classifies numeric targets with at most 20 values",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for the cleaned CSV, report, and trained model",
    )
    args = parser.parse_args()

    try:
        results = run_workflow(args.csv_file, args.target, args.output_dir, args.task)
    except (OSError, pd.errors.ParserError, ValueError) as error:
        parser.error(str(error))
    for name, path in results.items():
        if name != "metrics":
            print(f"{name.replace('_', ' ').title()}: {path}")
    print(f"Test metrics: {results['metrics']}")


if __name__ == "__main__":
    main()
