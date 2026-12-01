"""A compact, bounded description of a dataset for the AI model.

Only column names, types, counts, and a few example values are included,
never the full file.
"""

from __future__ import annotations

import pandas as pd

from tools import check_structure
from tools.utils import column_kind, is_identifier, to_json_safe

MAX_COLUMNS = 60
MAX_EXAMPLES = 3
MAX_LISTED_VALUES = 30  # categorical columns with at most this many values list them all
MAX_TEXT = 60


def column_role(df: pd.DataFrame, column: str) -> str:
    """Classify a column as 'measure', 'identifier', 'dimension', or 'date'.

    Identifiers are numbers or codes that label rows (IDs, ZIP codes). Summing
    or averaging them is meaningless, so the agent is told to avoid it.
    """
    kind = column_kind(df[column])
    if kind == "datetime":
        return "date"
    if is_identifier(df, column):
        return "identifier"
    return "measure" if kind == "numeric" else "dimension"


def build_schema_summary(df: pd.DataFrame, dataset_name: str = "dataset") -> dict:
    columns = []
    for column in list(df.columns)[:MAX_COLUMNS]:
        series = df[column]
        non_null = series.dropna()
        info = {
            "name": str(column),
            "kind": column_kind(series),
            "role": column_role(df, column),
            "missing": int(series.isna().sum()),
            "unique": int(non_null.nunique()),
        }
        uniques = non_null.drop_duplicates()
        if info["kind"] in ("categorical", "boolean") and info["unique"] <= MAX_LISTED_VALUES:
            info["values"] = [_short(v) for v in sorted(uniques.tolist(), key=str)]
        else:
            info["examples"] = [_short(v) for v in uniques.head(MAX_EXAMPLES).tolist()]
        if info["kind"] in ("numeric", "datetime") and not non_null.empty:
            info["min"], info["max"] = _short(non_null.min()), _short(non_null.max())
        columns.append(info)

    return to_json_safe({
        "dataset_name": _short(dataset_name),
        "rows": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "columns_omitted": max(0, df.shape[1] - MAX_COLUMNS),
        **_structure(df),
    })


def _short(value):
    value = to_json_safe(value)
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "..."
    return value


def _structure(df: pd.DataFrame) -> dict:
    report = check_structure(df)
    return {"structure_warnings": report["warnings"], "flat_table": report["flat_table"]}
