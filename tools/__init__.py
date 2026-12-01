"""Deterministic data analysis tools for the AI Data Analyst Agent.

Every function here computes its answer with pandas. The AI agent (Phase 3)
will only *choose* which tool to call and with which arguments; it never
calculates numbers itself and never runs its own code.

Usage:
    from tools import load_csv, get_dataset_overview, aggregate_data
"""

from .aggregation import (
    AGGREGATIONS,
    FREQUENCIES,
    aggregate_by_time,
    aggregate_data,
    aggregate_measures,
    compute_metric,
)
from .charts import CHART_AGGREGATIONS, CHART_TYPES, create_chart
from .filtering import OPERATORS, filter_data, get_top_n
from .inspection import get_column_info, get_dataset_overview, preview_rows
from .loader import file_type, list_sheets, load_csv, load_excel, load_file
from .quality import check_data_quality, detect_outliers
from .structure import check_structure
from .statistics import correlation_matrix, describe_categorical, describe_numeric
from .utils import ToolError, dataframe_to_records, to_json_safe

__all__ = [
    "AGGREGATIONS", "CHART_AGGREGATIONS", "CHART_TYPES", "FREQUENCIES", "OPERATORS",
    "ToolError", "aggregate_by_time", "aggregate_data", "aggregate_measures",
    "check_data_quality",
    "check_structure", "compute_metric", "correlation_matrix", "create_chart",
    "dataframe_to_records", "describe_categorical", "describe_numeric", "detect_outliers",
    "file_type", "filter_data", "get_column_info", "get_dataset_overview", "get_top_n",
    "list_sheets", "load_csv", "load_excel", "load_file", "preview_rows", "to_json_safe",
]
