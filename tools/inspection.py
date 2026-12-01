"""Dataset inspection: what is in this CSV?"""

from __future__ import annotations

import pandas as pd

from .utils import (
    ToolError,
    column_kind,
    dataframe_to_records,
    to_json_safe,
    validate_choice,
    validate_column,
    validate_dataframe,
    validate_positive_int,
)


def get_dataset_overview(df: pd.DataFrame, sample_values: int = 3) -> dict:
    """Summarize the shape and columns of a dataset.

    Returns the number of rows/columns and, for each column: its type, kind
    (numeric / categorical / datetime / boolean), missing count, unique count,
    and a few example values.
    """
    validate_dataframe(df)
    sample_values = validate_positive_int(sample_values, "sample_values", maximum=20)

    columns = []
    for name in df.columns:
        series = df[name]
        examples = series.dropna().drop_duplicates().head(sample_values).tolist()
        columns.append({
            "name": str(name),
            "dtype": str(series.dtype),
            "kind": column_kind(series),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
            "examples": to_json_safe(examples),
        })

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_details": columns,
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }


def get_column_info(df: pd.DataFrame, column: str, top_n: int = 5) -> dict:
    """Detailed information about one column.

    Numeric columns get min/max/mean; datetime columns get the date range;
    other columns get their most frequent values.
    """
    validate_dataframe(df)
    validate_column(df, column)
    top_n = validate_positive_int(top_n, "top_n", maximum=50)
    series = df[column]
    kind = column_kind(series)

    info = {
        "name": column,
        "dtype": str(series.dtype),
        "kind": kind,
        "count": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
        "unique": int(series.nunique(dropna=True)),
    }
    if series.notna().sum() == 0:
        return to_json_safe(info)

    if kind == "numeric":
        info.update(min=series.min(), max=series.max(), mean=series.mean())
    elif kind == "datetime":
        info.update(min=series.min(), max=series.max())
    else:
        counts = series.value_counts(dropna=True).head(top_n)
        info["top_values"] = [{"value": v, "count": int(c)} for v, c in counts.items()]
    return to_json_safe(info)


def preview_rows(df: pd.DataFrame, n: int = 5, position: str = "head") -> dict:
    """Return the first, last, or a fixed random sample of ``n`` rows as JSON-safe records.

    ``position="sample"`` uses a fixed random seed, so results are repeatable.
    """
    validate_dataframe(df)
    n = validate_positive_int(n, "n", maximum=100)
    position = validate_choice(position, ["head", "tail", "sample"], "position")

    if position == "head":
        subset = df.head(n)
    elif position == "tail":
        subset = df.tail(n)
    else:
        subset = df.sample(n=min(n, len(df)), random_state=42)
    if subset.empty:  # pragma: no cover - guarded by validate_dataframe
        raise ToolError("No rows to preview.")
    return dataframe_to_records(subset, max_rows=n)
