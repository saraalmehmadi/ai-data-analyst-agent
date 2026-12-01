"""Safe loading of CSV and Excel (.xlsx) files.

Works for a file path, a file-like object (such as a Streamlit upload), or raw bytes.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import ToolError, parse_date_strings

# Encodings tried in order. latin-1 never fails, so it is the last resort.
_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

MAX_FILE_SIZE_MB = 200
SUPPORTED_EXTENSIONS = (".csv", ".xlsx")

_ZIP_MAGIC = b"PK\x03\x04"                     # .xlsx files are zip archives
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy .xls files


def file_type(data: bytes, filename: str = "") -> str:
    """Detect 'csv' or 'xlsx' from the file content (and name as a hint)."""
    if data.startswith(_OLE_MAGIC):
        raise ToolError("Old Excel files (.xls) are not supported. Save the file as .xlsx or .csv.")
    if data.startswith(_ZIP_MAGIC):
        return "xlsx"
    if filename.lower().endswith(".xlsx"):
        raise ToolError("The file has an .xlsx name but is not a valid Excel file.")
    return "csv"


def list_sheets(data: bytes) -> list[str]:
    """Worksheet names of an .xlsx file, in workbook order."""
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True)
    except (zipfile.BadZipFile, KeyError, OSError, ValueError) as exc:
        raise ToolError(f"The Excel file could not be opened ({type(exc).__name__}).") from None
    try:
        return list(workbook.sheetnames)
    finally:
        workbook.close()


def load_file(data: bytes, filename: str = "", sheet: str | None = None,
              parse_dates: bool = True) -> pd.DataFrame:
    """Load CSV or Excel bytes. For Excel, ``sheet`` picks a worksheet (default: the first)."""
    if file_type(data, filename) == "xlsx":
        return load_excel(data, sheet, parse_dates)
    return load_csv(io.BytesIO(data), parse_dates)


def load_excel(source: Any, sheet: str | None = None, parse_dates: bool = True) -> pd.DataFrame:
    """Read one worksheet of an .xlsx file.

    Raises:
        ToolError: if the file is not a valid .xlsx, the sheet does not exist, or it is empty.
    """
    raw = _read_bytes(source, allowed=(".xlsx",))
    _check_size(raw)
    sheets = list_sheets(raw)
    if not sheets:
        raise ToolError("The Excel file has no worksheets.")
    sheet = sheets[0] if sheet is None else sheet
    if sheet not in sheets:
        raise ToolError(f"Worksheet '{sheet}' not found. Available sheets: {', '.join(sheets)}.")
    try:
        df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine="openpyxl")
        if df.shape[1] == 0:
            raise ToolError(f"Worksheet '{sheet}' is empty.")
        text = pd.read_excel(io.BytesIO(raw), sheet_name=sheet, engine="openpyxl", dtype=str)
    except ValueError as exc:
        raise ToolError(f"The worksheet could not be read: {exc}") from None
    df = _keep_leading_zeros(df, text)
    df = _unmix_object_columns(df)
    return _finish(df, parse_dates)


def load_csv(source: Any, parse_dates: bool = True) -> pd.DataFrame:
    """Read a CSV file into a DataFrame.

    Args:
        source: A file path (str/Path) or a binary/text file-like object.
        parse_dates: If True, text columns whose values *all* match one known date
            format (see ``utils.DATE_FORMATS``) are converted to datetime. Columns
            with any non-date value, or ambiguous day/month order, stay as text.

    Numbers with leading zeros (ZIP codes, IDs like "007") are kept as text.

    Raises:
        ToolError: if the file is missing, too large, empty, or not a readable CSV.
    """
    raw = _read_bytes(source, allowed=(".csv",))
    _check_size(raw)
    if not raw.strip():
        raise ToolError("The file is empty.")

    df = None
    for encoding in _ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            text = pd.read_csv(io.BytesIO(raw), encoding=encoding, dtype=str)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            raise ToolError("The file has no columns to read.") from None
        except pd.errors.ParserError as exc:
            raise ToolError(f"The file is not a valid CSV: {exc}") from None
    if df is None:  # pragma: no cover - latin-1 decodes any bytes
        raise ToolError("Could not decode the file. Please save it as UTF-8.")

    df = _keep_leading_zeros(df, text)
    return _finish(df, parse_dates)


def detect_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` where fully-parseable text columns become datetimes."""
    result = df.copy()
    for column in result.columns:
        series = result[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        parsed, _ = parse_date_strings(series)
        if parsed is not None and parsed.notna().sum() == len(non_null):
            result[column] = parsed
    return result


def _finish(df: pd.DataFrame, parse_dates: bool) -> pd.DataFrame:
    """Checks shared by CSV and Excel: clean header names, reject unusable tables."""
    # pandas renames exact duplicates to "name.1"; trimming spaces can still
    # create duplicates (e.g. "a" and " a"), which would make columns ambiguous.
    names = [str(c).strip() for c in df.columns]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ToolError(f"The file has duplicate column names: {', '.join(duplicates)}.")
    df.columns = names
    if df.empty or df.isna().all().all():
        raise ToolError("The file has column names but no data rows.")
    if parse_dates:
        df = detect_date_columns(df)
    return df


def _keep_leading_zeros(df: pd.DataFrame, text: pd.DataFrame) -> pd.DataFrame:
    """Keep numeric-looking identifiers such as ZIP codes ("01234") as text.

    pandas would read them as numbers and drop the leading zeros.
    """
    result = df.copy()
    for column in result.columns:
        if pd.api.types.is_numeric_dtype(result[column]):
            raw = text[column].dropna().str.strip()
            if raw.str.match(r"^[-+]?0\d").any():
                result[column] = text[column]
    return result


def _unmix_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Excel columns can mix numbers and text in one column. Show such values as text
    (the content is unchanged) so the column behaves like a normal category column."""
    result = df.copy()
    for column in result.columns:
        series = result[column]
        if pd.api.types.is_object_dtype(series):
            kinds = {type(v).__name__ for v in series.dropna()}
            if len(kinds) > 1:
                result[column] = series.map(lambda v: v if pd.isna(v) else str(v))
    return result


def _check_size(raw: bytes) -> None:
    if len(raw) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ToolError(f"The file is larger than {MAX_FILE_SIZE_MB} MB.")


def _read_bytes(source: Any, allowed: tuple[str, ...]) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ToolError(f"File not found: {path}")
        if path.suffix.lower() not in allowed:
            raise ToolError(f"Only {' and '.join(allowed)} files are supported here.")
        return path.read_bytes()
    if hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        return data.encode("utf-8") if isinstance(data, str) else bytes(data)
    raise ToolError("Provide a file path or an uploaded file object.")
