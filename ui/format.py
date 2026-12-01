"""Display formatting. Changes how numbers look on screen, never the data itself."""

from __future__ import annotations

import pandas as pd


def display_table(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of ``df`` for display: whole-number floats shown without '.0', others rounded to 2."""
    result = df.copy()
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_float_dtype(series):
            values = series.dropna()
            if not values.empty and (values == values.round()).all() and values.abs().max() < 2**53:
                result[column] = series.astype("Int64")
            else:
                result[column] = series.round(2)
    return result


def format_number(value) -> str:
    """1500.0 -> '1,500'; 4.256 -> '4.26'; 75.9 -> '75.9'; None -> 'No data'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "No data"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def format_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Format every number as text. For summary tables that mix different measures."""
    return df.map(format_number)
