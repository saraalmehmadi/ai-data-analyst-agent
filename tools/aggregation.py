"""Group-by and time-based aggregation."""

from __future__ import annotations

import pandas as pd

from .utils import (
    ToolError,
    is_datetime,
    is_numeric,
    parse_date_strings,
    to_json_safe,
    validate_choice,
    validate_column,
    validate_columns,
    validate_dataframe,
    validate_numeric_column,
    validate_positive_int,
)

AGGREGATIONS = ["sum", "mean", "median", "min", "max", "count", "nunique", "std"]

# Friendly names -> pandas period codes.
FREQUENCIES = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}


def aggregate_data(
    df: pd.DataFrame,
    group_by: str | list[str],
    value_column: str | None = None,
    aggregation: str = "sum",
    sort: str = "desc",
    top_n: int | None = None,
) -> pd.DataFrame:
    """Group rows and compute one aggregate, e.g. total sales per region.

    Args:
        group_by: Column (or list of columns) to group by.
        value_column: Column to aggregate. Optional when ``aggregation="count"``
            (then rows per group are counted).
        aggregation: One of AGGREGATIONS.
        sort: "desc", "asc" (by the result value), or "none" (by group labels).
        top_n: Keep only the first ``top_n`` groups after sorting.

    Returns:
        A new DataFrame with the group columns and one result column named
        "<aggregation>_<value_column>" (or "row_count").
    """
    validate_dataframe(df)
    group_cols = validate_columns(df, group_by)
    aggregation = validate_choice(aggregation, AGGREGATIONS, "aggregation")
    sort = validate_choice(sort, ["desc", "asc", "none"], "sort")

    grouped = df.groupby(group_cols, dropna=False, sort=True)
    if value_column is None:
        if aggregation != "count":
            raise ToolError(f"value_column is required for aggregation '{aggregation}'.")
        result = grouped.size().reset_index(name="row_count")
        result_col = "row_count"
    else:
        validate_column(df, value_column)
        if value_column in group_cols:
            raise ToolError("value_column cannot also be a group_by column.")
        if aggregation not in ("count", "nunique"):
            validate_numeric_column(df, value_column)
        result_col = f"{aggregation}_{value_column}"
        result = _apply(grouped[value_column], aggregation).reset_index(name=result_col)

    return _sort_and_limit(result, result_col, group_cols, sort, top_n)


MAX_MEASURES = 8


def aggregate_measures(
    df: pd.DataFrame,
    group_by: str | list[str],
    measures: list,
    sort: str = "desc",
    top_n: int | None = None,
) -> pd.DataFrame:
    """Group rows and compute several measures at once, e.g. total sales AND total profit
    per region.

    Args:
        measures: list of {"column": ..., "aggregation": ...} (aggregation defaults to "sum").
        sort: "desc"/"asc" by the first measure, or "none" (by group labels).

    Returns:
        A new DataFrame with the group columns and one column per measure, named
        "<aggregation>_<column>".
    """
    validate_dataframe(df)
    group_cols = validate_columns(df, group_by)
    sort = validate_choice(sort, ["desc", "asc", "none"], "sort")
    if not isinstance(measures, list) or not measures:
        raise ToolError("Provide at least one measure, e.g. {'column': 'sales', 'aggregation': 'sum'}.")
    if len(measures) > MAX_MEASURES:
        raise ToolError(f"At most {MAX_MEASURES} measures can be calculated at once.")

    parsed = []
    for measure in measures:
        if not isinstance(measure, dict):
            raise ToolError(f"Each measure must be an object with 'column' and 'aggregation', got {measure!r}.")
        column = validate_column(df, measure.get("column"))
        aggregation = validate_choice(measure.get("aggregation", "sum"), AGGREGATIONS, "aggregation")
        if column in group_cols:
            raise ToolError(f"'{column}' cannot be both a group_by column and a measure.")
        if aggregation not in ("count", "nunique"):
            validate_numeric_column(df, column)
        parsed.append((column, aggregation, f"{aggregation}_{column}"))
    names = [name for *_, name in parsed]
    if len(set(names)) != len(names):
        raise ToolError("The same measure was requested twice.")

    grouped = df.groupby(group_cols, dropna=False, sort=True)
    parts = [_apply(grouped[column], aggregation).rename(name) for column, aggregation, name in parsed]
    result = pd.concat(parts, axis=1).reset_index()
    return _sort_and_limit(result, names[0], group_cols, sort, top_n)


def compute_metric(
    df: pd.DataFrame,
    value_column: str | None = None,
    aggregation: str = "sum",
) -> dict:
    """One number for the whole dataset, e.g. total revenue or number of rows.

    Returns ``{"aggregation", "value_column", "value", "rows", "values_used", "missing"}``.
    ``value`` is None (not 0) when the column has no values.
    """
    validate_dataframe(df, allow_empty=True)
    aggregation = validate_choice(aggregation, AGGREGATIONS, "aggregation")
    if value_column is None:
        if aggregation != "count":
            raise ToolError(f"value_column is required for aggregation '{aggregation}'.")
        return {"aggregation": "count", "value_column": None, "value": int(len(df)),
                "rows": int(len(df)), "values_used": int(len(df)), "missing": 0}

    validate_column(df, value_column)
    if aggregation not in ("count", "nunique"):
        validate_numeric_column(df, value_column)
    series = df[value_column]
    if aggregation == "sum":
        value = series.sum(min_count=1)
    elif aggregation == "nunique":
        value = series.nunique(dropna=True)
    else:
        value = series.agg(aggregation)
    return to_json_safe({
        "aggregation": aggregation,
        "value_column": value_column,
        "value": value,
        "rows": len(df),
        "values_used": int(series.notna().sum()),
        "missing": int(series.isna().sum()),
    })


def aggregate_by_time(
    df: pd.DataFrame,
    date_column: str,
    value_column: str | None = None,
    frequency: str = "month",
    aggregation: str = "sum",
) -> pd.DataFrame:
    """Aggregate values per time period (day/week/month/quarter/year), in date order.

    Text date columns are converted using the best-matching known format; rows with
    invalid dates are skipped. Ambiguous day/month dates raise a ToolError.
    A period whose values are all missing gets a missing (None) result, not 0.
    Returns a DataFrame with a "period" column (text like "2024-01") and a result column.
    """
    validate_dataframe(df)
    validate_column(df, date_column)
    frequency = validate_choice(frequency, list(FREQUENCIES), "frequency")
    aggregation = validate_choice(aggregation, AGGREGATIONS, "aggregation")

    dates = df[date_column]
    if not is_datetime(dates):
        if is_numeric(dates):
            raise ToolError(f"Column '{date_column}' is numeric, not a date column.")
        dates, reason = parse_date_strings(dates)
        if dates is None:
            raise ToolError(f"Column '{date_column}' does not contain valid dates ({reason}).")
    if dates.notna().sum() == 0:
        raise ToolError(f"Column '{date_column}' does not contain valid dates.")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)

    periods = dates.dt.to_period(FREQUENCIES[frequency]).rename("period")
    valid = periods.notna()

    if value_column is None:
        if aggregation != "count":
            raise ToolError(f"value_column is required for aggregation '{aggregation}'.")
        result = periods[valid].groupby(periods[valid]).size().reset_index(name="row_count")
    else:
        validate_column(df, value_column)
        if aggregation not in ("count", "nunique"):
            validate_numeric_column(df, value_column)
        values = df.loc[valid, value_column]
        result = _apply(values.groupby(periods[valid]), aggregation).reset_index(
            name=f"{aggregation}_{value_column}"
        )

    result = result.sort_values("period").reset_index(drop=True)
    result["period"] = result["period"].astype(str)
    return result


def _apply(grouped, aggregation: str) -> pd.Series:
    # A group whose values are all missing has no total: return NaN, not 0.
    if aggregation == "sum":
        return grouped.sum(min_count=1)
    return grouped.agg(aggregation)


def _sort_and_limit(result, result_col, group_cols, sort, top_n) -> pd.DataFrame:
    if sort != "none":
        # Stable sort with group labels as tie-breaker -> deterministic order.
        result = result.sort_values(
            [result_col, *group_cols],
            ascending=[sort == "asc"] + [True] * len(group_cols),
            kind="mergesort",
            na_position="last",
        )
    if top_n is not None:
        top_n = validate_positive_int(top_n, "top_n")
        result = result.head(top_n)
    return result.reset_index(drop=True)
