"""Structure checks: does this file look like a clean, flat table?

Reports problems that make analysis unreliable (missing headers, total rows,
report or dashboard layouts). It only warns; the data is never changed.
"""

from __future__ import annotations

import re

import pandas as pd

from .utils import column_kind, validate_dataframe

_UNNAMED = re.compile(r"^(Unnamed: \d+(_level_\d+)?|\s*)$")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_TOTAL = re.compile(
    r"^\s*(grand\s*total|sub\s*-?\s*total|total|totals|sum|الإجمالي|الاجمالي|إجمالي|اجمالي|المجموع)\b",
    re.I,
)
SPARSE_LIMIT = 40  # percent of empty cells that suggests a report layout


def is_malformed_name(name) -> bool:
    """True for headers that are missing ('Unnamed: 3', blank) or look like data values."""
    text = str(name).strip()
    return bool(_UNNAMED.match(str(name)) or _NUMBER.match(text))


def check_structure(df: pd.DataFrame) -> dict:
    """Describe structural problems.

    Returns ``{"warnings": [...], "flat_table": bool}``. ``flat_table`` is False when
    the headers are mostly missing or look like data, or most cells are empty, i.e.
    the file is probably a report or dashboard rather than a clean table.
    """
    validate_dataframe(df)
    warnings = []
    names = [str(c) for c in df.columns]
    flat_table = True

    unnamed = [n for n in names if _UNNAMED.match(n)]
    if unnamed and len(unnamed) * 2 >= len(names) and len(names) >= 2:
        flat_table = False
        warnings.append(
            f"{len(unnamed)} of {len(names)} columns have no header name. The header row may not "
            "be the first row (common in reports with a title above the table)."
        )
    elif unnamed:
        warnings.append(f"{len(unnamed)} column(s) have no header name (e.g. '{unnamed[0]}').")

    numeric_names = [n for n in names if _NUMBER.match(n.strip())]
    if len(numeric_names) * 2 >= len(names) and len(names) >= 2:
        flat_table = False
        warnings.append("Most column names look like numbers. The file may be missing a header row.")

    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows:
        warnings.append(f"{empty_rows} completely empty row(s). The file may contain several tables.")

    total_rows = 0
    example = None
    for column in df.columns:
        if column_kind(df[column]) != "categorical":
            continue
        matches = df[column].dropna().astype(str)
        matches = matches[matches.str.match(_TOTAL)]
        if not matches.empty:
            total_rows = max(total_rows, len(matches))
            example = example or matches.iloc[0].strip()
    if total_rows:
        warnings.append(
            f"{total_rows} row(s) look like total or subtotal rows (e.g. '{example}'). "
            "Sums and averages may count them twice."
        )

    empty_percent = round(100 * df.isna().sum().sum() / df.size, 1)
    if empty_percent >= SPARSE_LIMIT:
        flat_table = False
        warnings.append(
            f"{empty_percent}% of cells are empty. This may be a formatted report or dashboard "
            "rather than a flat data table."
        )
    return {"warnings": warnings, "flat_table": flat_table}
