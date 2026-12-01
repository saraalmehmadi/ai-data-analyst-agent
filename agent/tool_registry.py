"""The only actions the AI model can take: a fixed set of registered analysis tools.

Each tool has:
- a declaration (name, description, JSON schema) sent to Gemini, and
- a handler that validates the arguments and calls the tested functions in `tools`.

Gemini never runs code. It can only ask for one of these tools by name, and every
argument is checked before anything is executed.
"""

from __future__ import annotations

import difflib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go

from tools import (
    AGGREGATIONS,
    CHART_AGGREGATIONS,
    CHART_TYPES,
    FREQUENCIES,
    OPERATORS,
    ToolError,
    aggregate_by_time,
    aggregate_data,
    aggregate_measures,
    check_data_quality,
    compute_metric,
    correlation_matrix,
    create_chart,
    dataframe_to_records,
    describe_categorical,
    describe_numeric,
    filter_data,
    get_column_info,
    get_top_n,
    to_json_safe,
)
from tools.utils import column_kind, is_datetime

from .labels import chart_title, filter_suffix, grouped_title, measure_label, period_title, word
from .schema import build_schema_summary, column_role

logger = logging.getLogger(__name__)

MAX_ROWS_TO_MODEL = 30      # rows of any table sent back to Gemini
MAX_ROWS_TO_UI = 500        # rows shown in the chat table
MAX_TEXT = 200              # characters per text value sent to Gemini
MAX_FILTERS = 10
MAX_ROW_COLUMNS = 15        # columns in a row listing when none are requested


class NoRows(Exception):
    """Filters matched no rows (an empty result, not an error)."""


@dataclass
class Artifact:
    """Something the chat shows below the answer: a table, a chart, or a single metric."""
    kind: str               # "table" | "chart" | "metric"
    title: str
    data: Any               # DataFrame | plotly Figure | dict
    mixed_units: bool = False  # table rows are different measures (format each cell)
    note: str | None = None    # short caution shown under a chart


@dataclass
class ToolOutcome:
    result: dict                                  # bounded JSON sent back to Gemini
    artifacts: list[Artifact] = field(default_factory=list)
    context: dict | None = None                   # set for successful analyses (memory)
    success: bool = True


# ---------------------------------------------------------------------------
# JSON schemas shared by several tools
# ---------------------------------------------------------------------------

_VALUE_SCHEMA = {
    "description": "Value to compare with. A list for 'in'/'not_in', [low, high] for "
                   "'between', dates as YYYY-MM-DD. Omit for 'is_null'/'not_null'.",
    "anyOf": [
        {"type": "string"}, {"type": "number"}, {"type": "boolean"},
        {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "number"}]}},
    ],
}
_FILTER_PROPS = {
    "filters": {
        "type": "array",
        "maxItems": MAX_FILTERS,
        "description": "Optional row filters applied before the calculation. Use exact "
                       "column names and dataset values.",
        "items": {
            "type": "object",
            "properties": {
                "column": {"type": "string"},
                "operator": {"type": "string", "enum": OPERATORS},
                "value": _VALUE_SCHEMA,
            },
            "required": ["column", "operator"],
        },
    },
    "filter_match": {"type": "string", "enum": ["all", "any"],
                     "description": "Combine filters with AND ('all', default) or OR ('any')."},
    "use_ui_filter": {"type": "boolean",
                      "description": "True only if the user explicitly asks to use the data "
                                     "filtered in the app's Filter tab."},
}


def _schema(properties: dict, required: list[str] | None = None, filters: bool = True) -> dict:
    props = {**properties, **(_FILTER_PROPS if filters else {})}
    return {"type": "object", "properties": props, "required": required or []}


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

class ToolExecutor:
    """Runs registered tools against one dataset. The DataFrames are never modified."""

    def __init__(self, df: pd.DataFrame, ui_filtered_df: pd.DataFrame | None = None,
                 dataset_name: str = "dataset", language: str = "English"):
        self.df = df
        self.ui_filtered_df = ui_filtered_df
        self.dataset_name = dataset_name
        self.language = language  # language of generated titles and labels

    def execute(self, name: str, args: Any) -> ToolOutcome:
        spec = TOOLS.get(name)
        if spec is None:
            return _error(f"Unknown tool '{name}'. Use only the provided tools.")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _error("Tool arguments must be an object.")
        args = {k: v for k, v in args.items() if k not in spec.ignored_args}
        unknown = set(args) - set(spec.declaration["parameters_json_schema"]["properties"])
        if unknown:
            return _error(f"Unknown argument(s) for {name}: {', '.join(sorted(unknown))}.")
        try:
            outcome = spec.handler(self, dict(args))
        except NoRows as exc:
            outcome = ToolOutcome(
                result={"status": "no_rows", "message": "No rows match these filters.",
                        "filters": to_json_safe(str(exc))},
                context={"tool": name, "arguments": _context_args(args)} if spec.analytical else None,
            )
        except ToolError as exc:
            return _error(str(exc))
        except Exception:  # never leak internals to the model or the user
            logger.exception("Tool %s failed", name)
            return _error("The tool failed unexpectedly. Try different arguments.")
        if spec.analytical and outcome.success and outcome.context is None:
            outcome.context = {"tool": name, "arguments": _context_args(args)}
        outcome.result = _bound(outcome.result)
        return outcome

    # -- data selection ----------------------------------------------------

    def select(self, args: dict) -> pd.DataFrame:
        """Pick the full or UI-filtered data, then apply the requested filters."""
        data = self.df
        if _opt_bool(args, "use_ui_filter"):
            if self.ui_filtered_df is None:
                raise ToolError("No filter is applied in the app's Filter tab.")
            data = self.ui_filtered_df
        filters = args.get("filters")
        if filters:
            if not isinstance(filters, list) or len(filters) > MAX_FILTERS:
                raise ToolError(f"filters must be a list of at most {MAX_FILTERS} conditions.")
            filters = [self._normalize_filter(data, f) for f in filters]
            match = _opt_str(args, "filter_match") or "all"
            data = filter_data(data, filters, match)
            if data.empty:
                raise NoRows(json.dumps(filters, ensure_ascii=False, default=str))
        if data.empty:
            raise NoRows("[]")
        return data

    @staticmethod
    def _normalize_filter(df: pd.DataFrame, condition: Any) -> Any:
        """Map text values to the dataset's exact spelling (case-insensitive).

        Unknown values raise an error listing the closest matches instead of
        silently returning zero rows.
        """
        if not isinstance(condition, dict):
            return condition
        column, operator = condition.get("column"), condition.get("operator")
        if (column not in df.columns or operator not in ("==", "!=", "in", "not_in")
                or column_kind(df[column]) != "categorical" or "value" not in condition):
            return condition
        actual = df[column].dropna().astype(str).unique().tolist()
        lookup = {v.strip().casefold(): v for v in actual}

        def fix(value):
            text = str(value).strip()
            if text in actual:
                return text
            if text.casefold() in lookup:
                return lookup[text.casefold()]
            close = difflib.get_close_matches(text, actual, n=5, cutoff=0.5)
            hint = f" Closest values: {', '.join(close)}." if close else ""
            raise ToolError(f"Value '{text}' does not exist in column '{column}'.{hint}")

        value = condition["value"]
        fixed = [fix(v) for v in value] if isinstance(value, list) else fix(value)
        return {**condition, "value": fixed}


@dataclass
class ToolSpec:
    declaration: dict
    handler: Callable[[ToolExecutor, dict], ToolOutcome]
    analytical: bool = True   # recorded as analysis context for follow-up questions
    ignored_args: frozenset = frozenset()  # accepted for compatibility, never used


TOOLS: dict[str, ToolSpec] = {}


def tool(name: str, description: str, parameters: dict, analytical: bool = True,
         ignored_args: tuple = ()):
    def register(handler):
        TOOLS[name] = ToolSpec(
            declaration={"name": name, "description": description,
                         "parameters_json_schema": parameters},
            handler=handler, analytical=analytical, ignored_args=frozenset(ignored_args),
        )
        return handler
    return register


def tool_declarations() -> list[dict]:
    return [spec.declaration for spec in TOOLS.values()]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool("get_dataset_overview",
      "Describe the dataset: row count and every column with its type, role "
      "(measure, identifier, dimension, date), missing count and example values.",
      _schema({}, filters=False), analytical=False)
def _overview(ex: ToolExecutor, args: dict) -> ToolOutcome:
    return ToolOutcome({"status": "ok", **build_schema_summary(ex.df, ex.dataset_name)})


@tool("check_data_quality",
      "Find data quality issues: missing values, duplicate rows, empty or constant "
      "columns, and outliers.",
      _schema({}))
def _quality(ex: ToolExecutor, args: dict) -> ToolOutcome:
    report = check_data_quality(ex.select(args))
    for info in report["outliers"].values():
        info["outlier_values"] = info["outlier_values"][:5]
    return ToolOutcome({"status": "ok", **report})


@tool("get_column_profile",
      "Details about one column: range for numbers/dates, or the most common values "
      "with counts and percentages for text columns.",
      _schema({"column": {"type": "string"}}, ["column"], filters=False), analytical=False)
def _profile(ex: ToolExecutor, args: dict) -> ToolOutcome:
    column = _req_str(args, "column")
    result = get_column_info(ex.df, column, top_n=20)
    if result["kind"] in ("categorical", "boolean"):
        result["frequencies"] = describe_categorical(ex.df, column, top_n=20)["top_values"]
        result.pop("top_values", None)
    result["role"] = column_role(ex.df, column)
    return ToolOutcome({"status": "ok", **result})


@tool("find_matching_values",
      "Find dataset values that match a word the user typed (handles typos and different "
      "capitalisation). Use it before filtering when unsure of the exact value spelling.",
      _schema({"query": {"type": "string"},
               "column": {"type": "string", "description": "Optional column to search."}},
              ["query"], filters=False), analytical=False)
def _find_values(ex: ToolExecutor, args: dict) -> ToolOutcome:
    query = _req_str(args, "query").strip().casefold()
    column = _opt_str(args, "column")
    if column is not None and column not in ex.df.columns:
        raise ToolError(f"Column '{column}' not found. Available columns: "
                        f"{', '.join(map(str, ex.df.columns))}.")
    columns = [column] if column else [
        c for c in ex.df.columns if column_kind(ex.df[c]) in ("categorical", "boolean")
    ]
    matches = {}
    for col in columns:
        values = ex.df[col].dropna().astype(str).unique().tolist()[:20000]
        folded = {v.casefold(): v for v in values}
        found = [v for v in values if query and (query in v.casefold() or v.casefold() in query)]
        if not found:  # fuzzy matches only when nothing matches directly
            found = [folded[m] for m in difflib.get_close_matches(query, list(folded), n=5, cutoff=0.6)]
        unique = list(dict.fromkeys(found))[:10]
        if unique:
            matches[str(col)] = unique
    return ToolOutcome({"status": "ok", "query": query, "matches": matches})


@tool("calculate_metric",
      "Calculate one number for the (optionally filtered) data: sum, mean, median, min, "
      "max, std, count of values, or nunique (distinct count). Omit value_column with "
      "aggregation 'count' to count rows.",
      _schema({"aggregation": {"type": "string", "enum": AGGREGATIONS},
               "value_column": {"type": "string"}}, ["aggregation"]))
def _metric(ex: ToolExecutor, args: dict) -> ToolOutcome:
    data = ex.select(args)
    result = compute_metric(data, _opt_str(args, "value_column"), _req_str(args, "aggregation"))
    result = _with_role_note(ex.df, result, result["value_column"], result["aggregation"])
    label = (measure_label(result["value_column"], result["aggregation"], ex.language)
             + filter_suffix(args.get("filters"), ex.language))
    return ToolOutcome({"status": "ok", **result, "filters_applied": bool(args.get("filters"))},
                       [Artifact("metric", label, result)])


_MEASURES_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": 8,
    "description": "Several measures in one call, e.g. total sales AND total profit. "
                   "Use instead of value_column/aggregation when the user asks for more "
                   "than one measure. Sorting uses the first measure.",
    "items": {"type": "object",
              "properties": {"column": {"type": "string"},
                             "aggregation": {"type": "string", "enum": AGGREGATIONS}},
              "required": ["column", "aggregation"]},
}


@tool("group_and_aggregate",
      "Group rows by one or more columns and aggregate per group, e.g. total revenue per "
      "region. For one measure use value_column + aggregation; for several measures use "
      "'measures'. Use for comparisons and rankings (sort + top_n).",
      _schema({
          "group_by": {"type": "array", "items": {"type": "string"}, "minItems": 1},
          "aggregation": {"type": "string", "enum": AGGREGATIONS},
          "value_column": {"type": "string",
                           "description": "Omit with aggregation 'count' to count rows."},
          "measures": _MEASURES_SCHEMA,
          "sort": {"type": "string", "enum": ["desc", "asc", "none"]},
          "top_n": {"type": "integer", "minimum": 1},
      }, ["group_by"]))
def _group(ex: ToolExecutor, args: dict) -> ToolOutcome:
    data = ex.select(args)
    group_by = _req_str_list(args, "group_by")
    sort, top_n = _opt_str(args, "sort") or "desc", _opt_int(args, "top_n")
    measures = args.get("measures")
    if measures:
        if args.get("value_column") or args.get("aggregation"):
            raise ToolError("Use either 'measures' or value_column/aggregation, not both.")
        table = aggregate_measures(data, group_by, measures, sort=sort, top_n=top_n)
        names = [c for c in table.columns if c not in group_by]
        result = {"status": "ok", "groups": len(table), "measures": names, **_records(table)}
        for m in measures:
            result = _with_role_note(ex.df, result, m.get("column"), m.get("aggregation"))
        labels = [measure_label(m.get("column"), m.get("aggregation", "sum"), ex.language)
                  for m in measures]
        title = grouped_title(labels, group_by, ex.language) + filter_suffix(args.get("filters"), ex.language)
        return ToolOutcome(result, [Artifact("table", title, table)])

    value_column = _opt_str(args, "value_column")
    aggregation = _req_str(args, "aggregation")
    table = aggregate_data(data, group_by, value_column, aggregation, sort=sort, top_n=top_n)
    result = {"status": "ok", "groups": len(table), **_records(table)}
    result = _with_role_note(ex.df, result, value_column, aggregation)
    title = (grouped_title([measure_label(value_column, aggregation, ex.language)], group_by, ex.language)
             + filter_suffix(args.get("filters"), ex.language))
    return ToolOutcome(result, [Artifact("table", title, table)])


@tool("aggregate_over_time",
      "Aggregate a value per time period (day, week, month, quarter, year) in date order. "
      "Use for trends and period comparisons.",
      _schema({
          "date_column": {"type": "string"},
          "frequency": {"type": "string", "enum": list(FREQUENCIES)},
          "aggregation": {"type": "string", "enum": AGGREGATIONS},
          "value_column": {"type": "string",
                           "description": "Omit with aggregation 'count' to count rows."},
      }, ["date_column", "frequency", "aggregation"]))
def _over_time(ex: ToolExecutor, args: dict) -> ToolOutcome:
    data = ex.select(args)
    value_column = _opt_str(args, "value_column")
    frequency = _req_str(args, "frequency")
    table = aggregate_by_time(data, _req_str(args, "date_column"), value_column, frequency,
                              _req_str(args, "aggregation"))
    result = {"status": "ok", "periods": len(table), **_records(table)}
    title = (period_title([measure_label(value_column, _req_str(args, "aggregation"), ex.language)],
                          frequency, ex.language) + filter_suffix(args.get("filters"), ex.language))
    return ToolOutcome(result, [Artifact("table", title, table)])


@tool("show_rows",
      "List matching rows, optionally sorted by a numeric column (largest first unless "
      "ascending is true). Returns how many rows match plus up to 'limit' rows.",
      _schema({
          "sort_by": {"type": "string"},
          "ascending": {"type": "boolean"},
          "limit": {"type": "integer", "minimum": 1, "maximum": 50},
          "columns": {"type": "array", "items": {"type": "string"}},
      }))
def _rows(ex: ToolExecutor, args: dict) -> ToolOutcome:
    data = ex.select(args)
    limit = min(_opt_int(args, "limit") or 10, 50)
    sort_by = _opt_str(args, "sort_by")
    rows = (get_top_n(data, sort_by, limit, bool(_opt_bool(args, "ascending")))
            if sort_by else data.head(limit))
    columns = _opt_str_list(args, "columns")
    if columns:
        missing = [c for c in columns if c not in data.columns]
        if missing:
            raise ToolError(f"Column(s) not found: {', '.join(missing)}.")
        rows = rows[columns]
    elif rows.shape[1] > MAX_ROW_COLUMNS:
        rows = rows.iloc[:, :MAX_ROW_COLUMNS]
    result = {"status": "ok", "matching_rows": len(data), **_records(rows)}
    title = f"{len(rows)} {word('of', ex.language)} {len(data):,} {word('matching', ex.language)}"
    return ToolOutcome(result, [Artifact("table", title, rows)])


@tool("describe_numeric_columns",
      "Summary statistics (count, missing, mean, std, min, quartiles, median, max, sum) "
      "for numeric columns.",
      _schema({"columns": {"type": "array", "items": {"type": "string"}}}))
def _describe(ex: ToolExecutor, args: dict) -> ToolOutcome:
    stats = describe_numeric(ex.select(args), _opt_str_list(args, "columns"))
    table = pd.DataFrame.from_dict(stats, orient="index").rename_axis("column").reset_index()
    return ToolOutcome({"status": "ok", "statistics": stats},
                       [Artifact("table", word("summary", ex.language), table, mixed_units=True)])


@tool("correlate_columns",
      "Correlation between numeric columns, with the strongest pairs first.",
      _schema({"columns": {"type": "array", "items": {"type": "string"}},
               "method": {"type": "string", "enum": ["pearson", "spearman", "kendall"]}}))
def _correlate(ex: ToolExecutor, args: dict) -> ToolOutcome:
    result = correlation_matrix(ex.select(args), _opt_str_list(args, "columns"),
                                _opt_str(args, "method") or "pearson")
    pairs = result["strongest_pairs"][:10]
    table = pd.DataFrame(pairs)
    return ToolOutcome({"status": "ok", "method": result["method"], "strongest_pairs": pairs},
                       [Artifact("table", word("correlations", ex.language), table)] if pairs else [])


@tool("create_chart",
      "Create an interactive chart. bar/line: x any column, y numeric (bar may omit y to "
      "count rows); rows sharing an x are combined with 'aggregation'. For SEVERAL measures "
      "in one bar/line chart (grouped bars, one color per measure), pass y as a list, e.g. "
      "['sales', 'profit'], and aggregation as one value or a list per measure. scatter: "
      "numeric x and y. histogram: numeric x only. box: numeric x, optional category y. pie: "
      "category x, optional numeric y. For date trends use bar/line with date_frequency.",
      _schema({
          "chart_type": {"type": "string", "enum": CHART_TYPES},
          "x": {"type": "string"},
          "y": {"description": "One numeric column, or a list of numeric columns (bar/line).",
                "anyOf": [{"type": "string"},
                          {"type": "array", "items": {"type": "string"}, "minItems": 1,
                           "maxItems": 8}]},
          "color": {"type": "string", "description": "Optional category column (max 8 values). "
                                                     "Not allowed with several y columns."},
          "aggregation": {"description": "One aggregation, or one per y column.",
                          "anyOf": [{"type": "string", "enum": CHART_AGGREGATIONS},
                                    {"type": "array",
                                     "items": {"type": "string", "enum": CHART_AGGREGATIONS}}]},
          "date_frequency": {"type": "string", "enum": list(FREQUENCIES),
                             "description": "Group a date x axis by period (bar/line only)."},
      }, ["chart_type", "x"]), ignored_args=("title",))
def _chart(ex: ToolExecutor, args: dict) -> ToolOutcome:
    data = ex.select(args)
    chart_type, x = _req_str(args, "chart_type"), _req_str(args, "x")
    color = _opt_str(args, "color")
    ys = _opt_str_list(args, "y")
    aggregations = _opt_str_list(args, "aggregation") or ["sum"]
    if ys and len(aggregations) == 1:
        aggregations = aggregations * len(ys)
    if ys and len(aggregations) != len(ys):
        raise ToolError("Give one aggregation per y column (or a single one for all).")
    frequency = _opt_str(args, "date_frequency")
    if frequency:
        if chart_type not in ("bar", "line"):
            raise ToolError("date_frequency works only with bar and line charts.")
        if x not in data.columns or not is_datetime(data[x]):
            raise ToolError(f"date_frequency needs a date column on x; '{x}' is not a date column.")
        if color:
            raise ToolError("date_frequency cannot be combined with color.")
        if not ys:
            table = aggregate_by_time(data, x, None, frequency, "count")
            fig = create_chart(table, chart_type, "period", "row_count", title=chart_title(
                chart_type, x, None, ["count"], ex.language, frequency, args.get("filters")))
        else:
            # One time series per measure (tested tool), joined on the period.
            same = len(set(aggregations)) == 1
            table = None
            for col, agg in zip(ys, aggregations):
                part = aggregate_by_time(data, x, col, frequency, agg)
                part = part.rename(columns={part.columns[-1]: col if same else f"{agg} of {col}"})
                table = part if table is None else table.merge(part, on="period", how="outer")
            measures = [c for c in table.columns if c != "period"]
            fig = create_chart(table, chart_type, "period",
                               measures if len(measures) > 1 else measures[0],
                               title=chart_title(chart_type, x, ys, aggregations, ex.language,
                                                 frequency, args.get("filters")))
    else:
        y = ys if ys and len(ys) > 1 else (ys[0] if ys else None)
        aggregation = aggregations if ys and len(ys) > 1 else aggregations[0]
        # The title is generated from the validated configuration, never from free AI text.
        title = chart_title(chart_type, x, ys, aggregations, ex.language,
                            filters=args.get("filters"))
        fig = create_chart(data, chart_type, x, y, color=color, title=title,
                           aggregation=aggregation)
    # Tell the model exactly which measures are in the chart, so its answer and title match.
    if ys and len(ys) > 1:
        plotted = [t.name for t in fig.data]
    else:
        plotted = ys or ["row count"]
    summary = {"status": "ok", "chart": "created and shown to the user",
               "chart_type": chart_type, "title": fig.layout.title.text,
               "measures_plotted": plotted, "plotted_data": _figure_points(fig)}
    caution = _chart_caution(data, chart_type, x, frequency, ex.language)
    if caution:
        summary["caution"] = caution
    return ToolOutcome(summary, [Artifact("chart", fig.layout.title.text or "", fig, note=caution)])


_CAUTIONS = {
    "line_categories": {
        "English": "'{x}' has no natural order, so the line does not show a trend. A bar chart "
                   "compares these groups more accurately.",
        "Arabic": "العمود '{x}' ليس له ترتيب طبيعي، لذلك لا يعبّر الخط عن اتجاه زمني. المخطط "
                  "العمودي أدق لمقارنة هذه الفئات.",
    },
    "pie_many": {
        "English": "Smaller slices were combined into 'Other'; a bar chart shows every group.",
        "Arabic": "تم دمج الشرائح الصغيرة في 'Other'؛ المخطط العمودي يعرض كل الفئات.",
    },
}


def _chart_caution(data: pd.DataFrame, chart_type: str, x: str, frequency: str | None,
                   language: str) -> str | None:
    """A short, factual caution when a chart type can mislead for this data."""
    lang = "Arabic" if language == "Arabic" else "English"
    if chart_type == "line" and not frequency and column_kind(data[x]) in ("categorical", "boolean"):
        return _CAUTIONS["line_categories"][lang].format(x=x)
    if chart_type == "pie" and data[x].nunique() > 8:
        return _CAUTIONS["pie_many"][lang]
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _error(message: str) -> ToolOutcome:
    return ToolOutcome({"status": "error", "message": message}, success=False)


def _records(table: pd.DataFrame) -> dict:
    records = dataframe_to_records(table, max_rows=MAX_ROWS_TO_MODEL)
    return {"columns": records["columns"], "rows": records["rows"],
            "truncated": records["truncated"]}


def _with_role_note(df, result: dict, value_column, aggregation) -> dict:
    if (value_column and value_column in df.columns
            and column_role(df, value_column) == "identifier"
            and aggregation not in ("count", "nunique")):
        result["note"] = (f"'{value_column}' looks like an identifier; a {aggregation} of it "
                          "is usually not meaningful.")
    return result


def _figure_points(fig: go.Figure, max_traces: int = 8, max_points: int = 40) -> list:
    traces = []
    for trace in fig.data[:max_traces]:
        if trace.type == "pie":
            pairs = list(zip(trace.labels, trace.values))
        elif trace.type in ("bar", "scatter") and trace.x is not None and trace.y is not None:
            pairs = list(zip(trace.x, trace.y))
        else:
            traces.append({"name": trace.name, "type": trace.type})
            continue
        traces.append({"name": trace.name, "type": trace.type,
                       "points": to_json_safe(pairs[:max_points]),
                       "truncated": len(pairs) > max_points})
    return traces


def _context_args(args: dict) -> dict:
    return {k: v for k, v in args.items() if k != "title"}


def _bound(value: Any) -> Any:
    """Shorten long text so results sent to Gemini stay small."""
    if isinstance(value, dict):
        return {k: _bound(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_bound(v) for v in value]
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "..."
    return value


def _req_str(args: dict, key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"'{key}' is required and must be text.")
    return value


def _opt_str(args: dict, key: str) -> str | None:
    value = args.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ToolError(f"'{key}' must be text.")
    return value


def _opt_int(args: dict, key: str) -> int | None:
    value = args.get(key)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolError(f"'{key}' must be a positive whole number.")
    return value


def _opt_bool(args: dict, key: str) -> bool | None:
    value = args.get(key)
    if value is not None and not isinstance(value, bool):
        raise ToolError(f"'{key}' must be true or false.")
    return value


def _req_str_list(args: dict, key: str) -> list[str]:
    value = _opt_str_list(args, key)
    if not value:
        raise ToolError(f"'{key}' must be a non-empty list of column names.")
    return value


def _opt_str_list(args: dict, key: str) -> list[str] | None:
    value = args.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ToolError(f"'{key}' must be a list of column names.")
    return value


def replay_tool_calls(df: pd.DataFrame, tool_calls: list[dict], language: str = "English") -> list[Artifact]:
    """Recreate the tables and charts of a saved answer from its tool calls.

    Used when a saved conversation is reopened with the matching dataset. Only
    successful calls are replayed; calls that used the app's Filter tab are skipped
    because that filter is not saved.
    """
    executor = ToolExecutor(df, language=language)
    artifacts = []
    for call in tool_calls or []:
        arguments = call.get("arguments") or {}
        if call.get("status") != "ok" or call.get("name") not in TOOLS or arguments.get("use_ui_filter"):
            continue
        artifacts.extend(executor.execute(call["name"], dict(arguments)).artifacts)
    return artifacts
