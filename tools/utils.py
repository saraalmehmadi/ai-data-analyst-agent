"""Shared helpers: the ToolError exception, input validation, and JSON-safe conversion.

Every analysis tool uses these helpers so that:
- invalid input always produces a clear, human-readable ToolError, and
- results can be sent to an AI model as plain JSON (no NumPy/pandas types).
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any, Iterable

import numpy as np
import pandas as pd


class ToolError(ValueError):
    """Raised when a tool receives invalid input or cannot run on the given data.

    The message is written for humans (and for the AI agent), so it can be shown
    directly to the user.
    """


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_dataframe(df: Any, allow_empty: bool = False) -> pd.DataFrame:
    """Check that ``df`` is a pandas DataFrame (and, by default, not empty)."""
    if not isinstance(df, pd.DataFrame):
        raise ToolError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if not allow_empty and df.empty:
        raise ToolError("The dataset is empty (no rows or no columns).")
    return df


def validate_column(df: pd.DataFrame, column: Any) -> str:
    """Check that ``column`` exists in ``df`` and return it.

    Unknown names produce an error that lists the available columns, which helps
    the AI agent correct itself.
    """
    if not isinstance(column, str) or not column:
        raise ToolError(f"Column name must be a non-empty string, got {column!r}.")
    if column not in df.columns:
        available = ", ".join(map(str, df.columns))
        raise ToolError(f"Column '{column}' not found. Available columns: {available}.")
    return column


def validate_columns(df: pd.DataFrame, columns: Any) -> list[str]:
    """Validate a single column name or a list of names; return a list."""
    if isinstance(columns, str):
        columns = [columns]
    if not isinstance(columns, (list, tuple)) or len(columns) == 0:
        raise ToolError("Provide at least one column name.")
    validated = [validate_column(df, c) for c in columns]
    if len(set(validated)) != len(validated):
        raise ToolError("The same column was listed more than once.")
    return validated


def validate_numeric_column(df: pd.DataFrame, column: Any) -> str:
    """Check that ``column`` exists and holds numbers (booleans are not numbers here)."""
    validate_column(df, column)
    if not is_numeric(df[column]):
        raise ToolError(
            f"Column '{column}' is not numeric (type: {df[column].dtype}). "
            "Choose a numeric column for this operation."
        )
    return column


def validate_choice(value: Any, allowed: Iterable[str], name: str) -> str:
    """Check that ``value`` is one of ``allowed`` (case-insensitive) and return it lower-cased."""
    allowed = list(allowed)
    if not isinstance(value, str) or value.lower() not in allowed:
        raise ToolError(f"Invalid {name} {value!r}. Allowed values: {', '.join(allowed)}.")
    return value.lower()


def validate_positive_int(value: Any, name: str, maximum: int | None = None) -> int:
    """Check that ``value`` is a positive whole number (optionally capped)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ToolError(f"{name} must be a positive whole number, got {value!r}.")
    if maximum is not None and value > maximum:
        raise ToolError(f"{name} must be at most {maximum}, got {value}.")
    return int(value)


# ---------------------------------------------------------------------------
# Column type helpers
# ---------------------------------------------------------------------------

def is_numeric(series: pd.Series) -> bool:
    """True for int/float columns. Booleans are treated as categories, not numbers."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def column_kind(series: pd.Series) -> str:
    """Classify a column as 'numeric', 'datetime', 'boolean', or 'categorical'."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if is_numeric(series):
        return "numeric"
    if is_datetime(series):
        return "datetime"
    return "categorical"


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_numeric(df[c])]


# Column names that usually hold identifiers (order_id, customerID, zip_code, sku ...).
_ID_NAME = re.compile(r"(?:^|[_\s\-])(id|code|zip|zipcode|postcode|sku|key|number|no|num|phone)$", re.I)
_CAMEL_ID = re.compile(r"[a-z](ID|Id)$")


def is_identifier(df: pd.DataFrame, column: str) -> bool:
    """True if a column most likely labels rows (IDs, codes) rather than measuring something.

    Numeric columns are judged by name only (e.g. 'order_id', 'customerID'), so real
    measures are never hidden. Text columns also count when every value is unique.
    """
    series = df[column]
    if is_datetime(series) or pd.api.types.is_bool_dtype(series):
        return False
    name = str(column).strip()
    if _ID_NAME.search(name) or _CAMEL_ID.search(name):
        return True
    if is_numeric(series):
        return False
    non_null = series.dropna()
    return len(non_null) > 10 and non_null.nunique() == len(non_null)


def measure_columns(df: pd.DataFrame) -> list[str]:
    """Numeric columns that are not likely identifiers."""
    return [c for c in numeric_columns(df) if not is_identifier(df, c)]


# Explicit date formats only. Free-form parsing turns text such as "1-2" or
# "May 12" into dates, and mixes day-first and month-first within one column.
DATE_FORMATS = [
    "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d.%m.%Y",
]
_AMBIGUOUS_PAIRS = {frozenset({"%d/%m/%Y", "%m/%d/%Y"})}


def parse_date_strings(series: pd.Series) -> tuple[pd.Series | None, str]:
    """Parse text dates using the single format that matches the most values.

    Returns ``(parsed_series, "")`` on success, or ``(None, reason)`` when no
    format matches or when day-first and month-first match equally well
    (e.g. "01/02/2024" could be 1 Feb or 2 Jan). Unparseable values become NaT.
    """
    text = series.astype("string").str.strip()
    scores = {}
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        scores[fmt] = (int(parsed.notna().sum()), parsed)
    best = max(count for count, _ in scores.values())
    if best == 0:
        return None, "no recognised date format"
    winners = {fmt for fmt, (count, _) in scores.items() if count == best}
    if len(winners) > 1 and any(pair <= winners for pair in _AMBIGUOUS_PAIRS):
        return None, "ambiguous day/month order; use YYYY-MM-DD dates"
    fmt = next(f for f in DATE_FORMATS if f in winners)
    return scores[fmt][1], ""


# ---------------------------------------------------------------------------
# JSON-safe conversion
# ---------------------------------------------------------------------------

def to_json_safe(value: Any, decimals: int = 4) -> Any:
    """Convert NumPy/pandas values into plain Python types that ``json.dumps`` accepts.

    - NaN / NaT / None  -> None
    - floats            -> rounded to ``decimals`` places
    - timestamps        -> ISO-8601 strings
    - dicts/lists       -> converted recursively
    """
    if isinstance(value, dict):
        return {str(k): to_json_safe(v, decimals) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_safe(v, decimals) for v in value]
    if isinstance(value, np.ndarray):
        return [to_json_safe(v, decimals) for v in value.tolist()]
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, decimals)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Period):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value if isinstance(value, str) else str(value)


def dataframe_to_records(df: pd.DataFrame, max_rows: int = 100) -> dict:
    """Convert a DataFrame into a JSON-safe dict with at most ``max_rows`` rows.

    Returns ``{"columns": [...], "rows": [{...}, ...], "total_rows": n, "truncated": bool}``.
    """
    validate_dataframe(df, allow_empty=True)
    max_rows = validate_positive_int(max_rows, "max_rows")
    subset = df.head(max_rows)
    rows = [
        {str(col): to_json_safe(val) for col, val in zip(subset.columns, row)}
        for row in subset.itertuples(index=False, name=None)
    ]
    return {
        "columns": [str(c) for c in df.columns],
        "rows": rows,
        "total_rows": int(len(df)),
        "truncated": bool(len(df) > max_rows),
    }
