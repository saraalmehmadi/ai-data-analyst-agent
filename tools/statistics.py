"""Descriptive statistics for numeric and categorical columns."""

from __future__ import annotations

import pandas as pd

from .utils import (
    ToolError,
    measure_columns,
    to_json_safe,
    validate_choice,
    validate_column,
    validate_columns,
    validate_dataframe,
    validate_numeric_column,
    validate_positive_int,
)


def describe_numeric(df: pd.DataFrame, columns: list[str] | str | None = None) -> dict:
    """Summary statistics for numeric columns.

    If ``columns`` is None, all numeric columns except likely identifiers (IDs, codes)
    are used; identifiers can still be requested explicitly.

    Standard deviation is the sample standard deviation (ddof=1), as in pandas.
    """
    validate_dataframe(df)
    if columns is None:
        columns = measure_columns(df)
        if not columns:
            raise ToolError("The dataset has no numeric measure columns "
                            "(identifier columns are excluded by default).")
    else:
        columns = validate_columns(df, columns)
        for col in columns:
            validate_numeric_column(df, col)

    stats = {}
    for col in columns:
        s = df[col].dropna()
        stats[col] = {
            "count": int(s.count()),
            "missing": int(df[col].isna().sum()),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "q25": s.quantile(0.25),
            "median": s.median(),
            "q75": s.quantile(0.75),
            "max": s.max(),
            "sum": s.sum(min_count=1),  # None when there are no values, not 0
        }
    return to_json_safe(stats)


def describe_categorical(df: pd.DataFrame, column: str, top_n: int = 10) -> dict:
    """Frequency table for one column: counts and percentages of the most common values.

    Ties are broken alphabetically so the output is always the same.
    """
    validate_dataframe(df)
    validate_column(df, column)
    top_n = validate_positive_int(top_n, "top_n", maximum=100)

    s = df[column].dropna()
    counts = (
        s.value_counts()
        .rename_axis("value")
        .reset_index(name="count")
        .sort_values(["count", "value"], ascending=[False, True], key=_sort_key)
    )
    total = int(len(s))
    top = counts.head(top_n)
    return to_json_safe({
        "column": column,
        "non_null": total,
        "missing": int(df[column].isna().sum()),
        "unique": int(len(counts)),
        "top_values": [
            {"value": v, "count": int(c), "percent": round(100 * c / total, 2)}
            for v, c in zip(top["value"], top["count"])
        ],
        "other_count": int(counts["count"].iloc[top_n:].sum()),
    })


def correlation_matrix(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
) -> dict:
    """Correlation between numeric columns, plus the pairs ranked by strength.

    By default, likely identifier columns are excluded.
    """
    validate_dataframe(df)
    method = validate_choice(method, ["pearson", "spearman", "kendall"], "method")
    if columns is None:
        columns = measure_columns(df)
    else:
        columns = validate_columns(df, columns)
        for col in columns:
            validate_numeric_column(df, col)
    if len(columns) < 2:
        raise ToolError("Correlation needs at least two numeric columns.")

    matrix = df[columns].corr(method=method)
    pairs = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            value = matrix.loc[a, b]
            if pd.notna(value):
                pairs.append({"column_a": a, "column_b": b, "correlation": value})
    pairs.sort(key=lambda p: (-abs(p["correlation"]), p["column_a"], p["column_b"]))

    return to_json_safe({
        "method": method,
        "matrix": {a: {b: matrix.loc[a, b] for b in columns} for a in columns},
        "strongest_pairs": pairs,
    })


def _sort_key(col: pd.Series) -> pd.Series:
    # Sort values as text so mixed types (e.g. numbers and strings) never fail.
    return col if col.name == "count" else col.astype(str)
