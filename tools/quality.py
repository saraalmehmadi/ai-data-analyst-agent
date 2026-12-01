"""Data quality checks: missing values, duplicates, constant columns, outliers."""

from __future__ import annotations

import pandas as pd

from .utils import (
    ToolError,
    numeric_columns,
    to_json_safe,
    validate_dataframe,
    validate_numeric_column,
)


def check_data_quality(df: pd.DataFrame) -> dict:
    """Run all quality checks and return the findings plus a plain-English issue list."""
    validate_dataframe(df)
    rows = len(df)

    missing = {}
    for col in df.columns:
        count = int(df[col].isna().sum())
        if count:
            missing[str(col)] = {"count": count, "percent": round(100 * count / rows, 2)}

    duplicate_rows = int(df.duplicated().sum())
    empty_columns = [str(c) for c in df.columns if df[c].isna().all()]
    constant_columns = [
        str(c) for c in df.columns
        if df[c].notna().any() and df[c].nunique(dropna=True) == 1
    ]
    outliers = {
        col: result for col in numeric_columns(df)
        if (result := detect_outliers(df, col))["outlier_count"] > 0
    }

    issues = []
    for col, info in missing.items():
        issues.append(f"Column '{col}' has {info['count']} missing values ({info['percent']}%).")
    if duplicate_rows:
        issues.append(f"{duplicate_rows} duplicate row(s) found.")
    for col in empty_columns:
        issues.append(f"Column '{col}' is completely empty.")
    for col in constant_columns:
        issues.append(f"Column '{col}' has the same value in every non-empty row.")
    for col, info in outliers.items():
        issues.append(f"Column '{col}' has {info['outlier_count']} potential outlier(s) (IQR method).")

    return to_json_safe({
        "rows": rows,
        "columns": int(df.shape[1]),
        "total_missing_cells": int(df.isna().sum().sum()),
        "missing_by_column": missing,
        "duplicate_rows": duplicate_rows,
        "empty_columns": empty_columns,
        "constant_columns": constant_columns,
        "outliers": outliers,
        "issues": issues,
        "is_clean": not issues,
    })


def detect_outliers(df: pd.DataFrame, column: str, multiplier: float = 1.5) -> dict:
    """Find outliers in a numeric column using the IQR rule.

    A value is an outlier if it is below Q1 - multiplier*IQR or above Q3 + multiplier*IQR.
    """
    validate_dataframe(df)
    validate_numeric_column(df, column)
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or multiplier <= 0:
        raise ToolError(f"multiplier must be a positive number, got {multiplier!r}.")

    values = df[column].dropna()
    if values.empty:
        return {"column": column, "outlier_count": 0, "lower_bound": None,
                "upper_bound": None, "outlier_values": []}

    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    outlier_values = values[(values < lower) | (values > upper)]

    return to_json_safe({
        "column": column,
        "q1": q1,
        "q3": q3,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": int(len(outlier_values)),
        "outlier_values": sorted(outlier_values.tolist())[:20],
    })
