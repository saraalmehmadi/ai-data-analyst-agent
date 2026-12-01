"""Interactive Plotly charts with input validation.

Charts are built only from existing columns, and the data is never changed.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .utils import (
    ToolError,
    column_kind,
    is_datetime,
    is_numeric,
    validate_choice,
    validate_column,
    validate_dataframe,
    validate_numeric_column,
)

CHART_TYPES = ["bar", "line", "scatter", "histogram", "box", "pie"]
CHART_AGGREGATIONS = ["sum", "mean", "median", "min", "max"]

# Colorblind-checked categorical palette, used in this fixed order.
PALETTE = ["#6655CC", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#2a78d6", "#e34948"]
MAX_COLOR_GROUPS = len(PALETTE)
MAX_PIE_SLICES = 8  # larger categories are folded into "Other"


def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: str,
    y: str | None = None,
    color: str | None = None,
    title: str | None = None,
    aggregation: str = "sum",
) -> go.Figure:
    """Build a Plotly figure.

    Column requirements per chart type:
        bar       x: any,              y: numeric (optional -> counts rows per x)
        line      x: any (dates best), y: numeric (required)
        scatter   x: numeric/date,     y: numeric (required)
        histogram x: numeric/date,     y: not used
        box       x: numeric (values), y: optional category to split by
        pie       x: category (names), y: numeric (optional -> counts rows per x)

    ``color`` is an optional column (at most 8 distinct values) to split series.

    Bar and line charts combine rows that share the same x (and color) value
    using ``aggregation`` (sum, mean, median, min, max), so each x has one value.
    Pie charts always sum.

    Several measures: for bar and line charts ``y`` may be a list of numeric columns
    (e.g. ["sales", "profit"]). Each measure becomes its own colored series with a
    legend entry (grouped bars). ``aggregation`` is then one value for all measures
    or a list with one aggregation per measure.
    """
    validate_dataframe(df)
    chart_type = validate_choice(chart_type, CHART_TYPES, "chart_type")
    validate_column(df, x)
    if title is not None and not isinstance(title, str):
        raise ToolError("title must be text.")
    if isinstance(y, (list, tuple)):
        ys = list(y)
        aggregations = (list(aggregation) if isinstance(aggregation, (list, tuple))
                        else [aggregation] * len(ys))
        if len(ys) > 1:
            fig, labels, aggregations = _multi_measure(df, chart_type, x, ys, aggregations, color)
            return _style(fig, title or _multi_title(labels, aggregations, x))
        if not ys or len(aggregations) != 1:
            raise ToolError("Give one aggregation per y column (or a single one for all).")
        y, aggregation = ys[0], aggregations[0]
    elif isinstance(aggregation, (list, tuple)):
        if len(aggregation) != 1:
            raise ToolError("Give one aggregation per y column (or a single one for all).")
        aggregation = aggregation[0]
    if y is not None:
        validate_column(df, y)
        if y == x:
            raise ToolError("x and y must be different columns.")
    if color is not None:
        validate_column(df, color)
        n_groups = df[color].nunique(dropna=True)
        if n_groups > MAX_COLOR_GROUPS:
            raise ToolError(
                f"Column '{color}' has {n_groups} distinct values; color supports at most "
                f"{MAX_COLOR_GROUPS}. Filter or aggregate the data first."
            )
    aggregation = validate_choice(aggregation, CHART_AGGREGATIONS, "aggregation")
    used = [c for c in (x, y) if c is not None]
    if df[used].dropna().empty:
        raise ToolError(f"No data to plot: {', '.join(used)} has no rows without missing values.")

    builder = {
        "bar": _bar, "line": _line, "scatter": _scatter,
        "histogram": _histogram, "box": _box, "pie": _pie,
    }[chart_type]
    fig = builder(df, x, y, color, aggregation)
    return _style(fig, title or _default_title(chart_type, x, y, aggregation))


# ---------------------------------------------------------------------------
# Builders - each receives already-validated column names
# ---------------------------------------------------------------------------

def _bar(df, x, y, color, aggregation):
    if y is None:
        keys = [x] if color is None else [x, color]
        data = df.groupby(keys, dropna=True).size().reset_index(name="count")
        return px.bar(data, x=x, y="count", color=color, color_discrete_sequence=PALETTE)
    data = _summarize(df, x, y, color, aggregation)
    return px.bar(data, x=x, y=y, color=color, color_discrete_sequence=PALETTE)


def _line(df, x, y, color, aggregation):
    if y is None:
        raise ToolError("A line chart needs a numeric y column.")
    data = _summarize(df, x, y, color, aggregation)
    return px.line(data, x=x, y=y, color=color, markers=True, color_discrete_sequence=PALETTE)


def _scatter(df, x, y, color, aggregation):
    if y is None:
        raise ToolError("A scatter chart needs a numeric y column.")
    _require_numeric_or_date(df, x)
    validate_numeric_column(df, y)
    return px.scatter(df, x=x, y=y, color=color, color_discrete_sequence=PALETTE)


def _histogram(df, x, y, color, aggregation):
    if y is not None:
        raise ToolError("A histogram uses only x; leave y empty.")
    _require_numeric_or_date(df, x)
    return px.histogram(df, x=x, color=color, color_discrete_sequence=PALETTE)


def _box(df, x, y, color, aggregation):
    validate_numeric_column(df, x)
    if y is not None and column_kind(df[y]) == "numeric":
        raise ToolError("For a box chart, y must be a category column to split by (or empty).")
    # Values go on the vertical axis, categories on the horizontal axis.
    return px.box(df, x=y, y=x, color=color, color_discrete_sequence=PALETTE)


def _pie(df, x, y, color, aggregation):
    if color is not None:
        raise ToolError("A pie chart does not support a color column.")
    if y is None:
        data = df[x].dropna().value_counts().rename_axis(x).reset_index(name="count")
        y = "count"
    else:
        validate_numeric_column(df, y)
        if (df[y] < 0).any():
            raise ToolError("A pie chart cannot show negative values.")
        data = df.groupby(x, dropna=True)[y].sum().reset_index()
    if data[y].sum() == 0:
        raise ToolError("A pie chart needs values above zero; all values are zero.")
    data = data.sort_values([y, x], ascending=[False, True], kind="mergesort")
    if len(data) > MAX_PIE_SLICES:
        keep = data.head(MAX_PIE_SLICES - 1)
        other = pd.DataFrame({x: ["Other"], y: [data[y].iloc[MAX_PIE_SLICES - 1:].sum()]})
        data = pd.concat([keep.astype({x: str}), other], ignore_index=True)
    return px.pie(data, names=x, values=y, color_discrete_sequence=PALETTE)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _summarize(df, x, y, color, aggregation):
    """One value per x (and color) group, sorted by x, so charts show exact totals."""
    validate_numeric_column(df, y)
    keys = [x] if color is None else [x, color]
    grouped = df.dropna(subset=[x, y]).groupby(keys, sort=True)[y]
    result = grouped.sum(min_count=1) if aggregation == "sum" else grouped.agg(aggregation)
    return result.reset_index().dropna(subset=[y])


def _multi_measure(df, chart_type, x, ys, aggregations, color):
    """Grouped bars / multi-line: one series per measure, all on one shared axis."""
    if chart_type not in ("bar", "line"):
        raise ToolError("Several measures can only be shown in a bar or line chart.")
    if color is not None:
        raise ToolError("color cannot be combined with several y columns; each measure gets its own color.")
    if len(ys) > MAX_COLOR_GROUPS:
        raise ToolError(f"At most {MAX_COLOR_GROUPS} measures can be shown in one chart.")
    if len(set(ys)) != len(ys):
        raise ToolError("The same y column was listed more than once.")
    if len(aggregations) != len(ys):
        raise ToolError("Give one aggregation per y column (or a single one for all).")
    aggregations = [validate_choice(a, CHART_AGGREGATIONS, "aggregation") for a in aggregations]
    for column in ys:
        validate_column(df, column)
        if column == x:
            raise ToolError("x and y must be different columns.")
        validate_numeric_column(df, column)

    same = len(set(aggregations)) == 1
    labels = [col if same else f"{agg} of {col}" for col, agg in zip(ys, aggregations)]
    grouped = df.dropna(subset=[x]).groupby(x, sort=True)
    parts = [
        (grouped[col].sum(min_count=1) if agg == "sum" else grouped[col].agg(agg)).rename(label)
        for col, agg, label in zip(ys, aggregations, labels)
    ]
    wide = pd.concat(parts, axis=1).reset_index()
    value_name = "Value" if x != "Value" else "Amount"
    long = wide.melt(id_vars=x, value_vars=labels, var_name="Measure", value_name=value_name)
    long = long.dropna(subset=[value_name])
    if long.empty:
        raise ToolError(f"No data to plot: {', '.join(ys)} have no values.")
    if chart_type == "bar":
        fig = px.bar(long, x=x, y=value_name, color="Measure", barmode="group",
                     color_discrete_sequence=PALETTE)
    else:
        fig = px.line(long, x=x, y=value_name, color="Measure", markers=True,
                      color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=True)
    return fig, labels, aggregations


def _multi_title(labels, aggregations, x):
    if len(set(aggregations)) == 1:
        return f"{' and '.join(labels)} ({aggregations[0]}) by {x}"
    return f"{' and '.join(labels)} by {x}"


def _require_numeric_or_date(df, column):
    if not (is_numeric(df[column]) or is_datetime(df[column])):
        raise ToolError(f"Column '{column}' must be numeric or a date for this chart.")


def _default_title(chart_type, x, y, aggregation):
    if chart_type == "histogram":
        return f"Distribution of {x}"
    if chart_type == "box":
        return f"{x} by {y}" if y else f"Distribution of {x}"
    if y is None:
        return f"Count by {x}"
    if chart_type in ("bar", "line"):
        return f"{y} ({aggregation}) by {x}"
    if chart_type == "pie":
        return f"{y} (sum) by {x}"
    return f"{y} by {x}"


def _style(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        template="plotly_white",
        colorway=PALETTE,
        hovermode="closest",
        legend_title_text="",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    # Thin, consistent marks for line and scatter traces.
    for trace in fig.data:
        if trace.type == "scatter":
            trace.update(marker=dict(size=8))
            if trace.mode and "lines" in trace.mode:
                trace.update(line=dict(width=2))
    if len(fig.data) > 1:
        fig.update_layout(showlegend=True)
    return fig
