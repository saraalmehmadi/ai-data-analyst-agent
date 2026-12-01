"""Row filtering with structured conditions.

Filters are plain data, e.g. ``{"column": "region", "operator": "==", "value": "North"}``.
Nothing is ever passed to ``eval`` or ``DataFrame.query``, so an AI model can request
filters without being able to run code.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .utils import (
    ToolError,
    is_datetime,
    is_numeric,
    validate_choice,
    validate_column,
    validate_dataframe,
    validate_numeric_column,
    validate_positive_int,
)

OPERATORS = [
    "==", "!=", ">", ">=", "<", "<=",
    "in", "not_in", "between", "contains", "is_null", "not_null",
]
_COMPARISONS = {">", ">=", "<", "<="}


def filter_data(
    df: pd.DataFrame,
    conditions: list[dict] | dict,
    match: str = "all",
) -> pd.DataFrame:
    """Return a new DataFrame with only the rows that meet the conditions.

    Args:
        conditions: One condition dict or a list of them. Each has "column",
            "operator" (see OPERATORS) and usually "value".
            - "in"/"not_in" expect a list of values.
            - "between" expects [low, high] (inclusive).
            - "contains" does a case-insensitive text search.
            - "is_null"/"not_null" need no value.
        match: "all" (AND) or "any" (OR).

    Missing values never match a comparison: "!=" and "not_in" skip them, just
    like ">" or "<". Use "is_null" to select missing values explicitly.
    Date values must be ISO-8601, e.g. "2024-03-01".
    """
    validate_dataframe(df, allow_empty=True)
    if isinstance(conditions, dict):
        conditions = [conditions]
    if not isinstance(conditions, list) or not conditions:
        raise ToolError("Provide at least one filter condition.")
    match = validate_choice(match, ["all", "any"], "match")

    masks = [_condition_mask(df, cond) for cond in conditions]
    combined = masks[0]
    for mask in masks[1:]:
        combined = (combined & mask) if match == "all" else (combined | mask)
    return df.loc[combined].copy()


def get_top_n(
    df: pd.DataFrame,
    column: str,
    n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Return the ``n`` rows with the largest (or smallest) values in a numeric column.

    Rows with missing values are excluded. Ties keep the original row order.
    """
    validate_dataframe(df)
    validate_numeric_column(df, column)
    n = validate_positive_int(n, "n")
    if not isinstance(ascending, bool):
        raise ToolError("ascending must be true or false.")
    ranked = df.dropna(subset=[column]).sort_values(column, ascending=ascending, kind="mergesort")
    return ranked.head(n).copy()


def _condition_mask(df: pd.DataFrame, condition: Any) -> pd.Series:
    if not isinstance(condition, dict):
        raise ToolError(f"Each condition must be an object, got {condition!r}.")
    column = validate_column(df, condition.get("column"))
    operator = condition.get("operator")
    if operator not in OPERATORS:
        raise ToolError(f"Invalid operator {operator!r}. Allowed: {', '.join(OPERATORS)}.")
    series = df[column]

    if operator == "is_null":
        return series.isna()
    if operator == "not_null":
        return series.notna()

    if "value" not in condition:
        raise ToolError(f"Operator '{operator}' needs a 'value'.")
    value = condition["value"]

    if operator in ("in", "not_in"):
        if not isinstance(value, list) or not value:
            raise ToolError(f"Operator '{operator}' needs a non-empty list of values.")
        values = [_coerce(series, v, column) for v in value]
        mask = series.isin(values)
        return (~mask & series.notna()) if operator == "not_in" else mask

    if operator == "between":
        if not isinstance(value, list) or len(value) != 2:
            raise ToolError("Operator 'between' needs a list of two values: [low, high].")
        _require_ordered(series, column, operator)
        low, high = (_coerce(series, v, column) for v in value)
        if low > high:
            raise ToolError("For 'between', the first value must not exceed the second.")
        return series.between(low, high, inclusive="both")

    if operator == "contains":
        if not isinstance(value, str) or not value:
            raise ToolError("Operator 'contains' needs a non-empty text value.")
        return series.astype(str).str.contains(value, case=False, regex=False) & series.notna()

    if operator in _COMPARISONS:
        _require_ordered(series, column, operator)
    value = _coerce(series, value, column)
    if operator == "==":
        return series == value
    if operator == "!=":
        return (series != value) & series.notna()
    if operator == ">":
        return series > value
    if operator == ">=":
        return series >= value
    if operator == "<":
        return series < value
    return series <= value


def _require_ordered(series: pd.Series, column: str, operator: str) -> None:
    if not (is_numeric(series) or is_datetime(series)):
        raise ToolError(f"Operator '{operator}' needs a numeric or date column; '{column}' is text.")


def _coerce(series: pd.Series, value: Any, column: str) -> Any:
    """Convert a filter value (often text from the AI) to the column's type."""
    if value is None:
        raise ToolError("Filter values cannot be null; use 'is_null' instead.")
    if is_numeric(series):
        if isinstance(value, bool):
            raise ToolError(f"Column '{column}' is numeric; got a true/false value.")
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ToolError(f"Column '{column}' is numeric; '{value}' is not a number.") from None
    if is_datetime(series):
        # ISO only: "03/04/2024" could mean 3 April or 4 March.
        parsed = pd.to_datetime(str(value), format="ISO8601", errors="coerce")
        if pd.isna(parsed):
            raise ToolError(
                f"Column '{column}' holds dates; '{value}' is not a valid date. "
                "Use the YYYY-MM-DD format."
            )
        tz = getattr(series.dt, "tz", None)
        if tz is not None and parsed.tzinfo is None:
            parsed = parsed.tz_localize(tz)
        return parsed
    if pd.api.types.is_bool_dtype(series):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0"):
            return False
        raise ToolError(f"Column '{column}' is true/false; '{value}' is not a boolean.")
    return value
