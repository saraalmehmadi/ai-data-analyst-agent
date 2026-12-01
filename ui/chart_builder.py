"""Interactive chart builder on top of tools.create_chart."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from tools import CHART_AGGREGATIONS, FREQUENCIES, ToolError, aggregate_by_time, create_chart
from tools.charts import MAX_COLOR_GROUPS
from tools.utils import column_kind

from .downloads import chart_download_menu
from .theme import show_figure

CHART_LABELS = {
    "bar": ":material/bar_chart: Bar",
    "line": ":material/show_chart: Line",
    "scatter": ":material/scatter_plot: Scatter",
    "histogram": ":material/equalizer: Histogram",
    "box": ":material/candlestick_chart: Box",
    "pie": ":material/pie_chart: Pie",
}
NONE = "(none)"
COUNT = "(count rows)"


def render_chart_builder(df: pd.DataFrame) -> None:
    filtered = st.session_state.get("filtered_df")
    if filtered is not None:
        source = st.radio(
            "Data", ["Full dataset", "Filtered data"], horizontal=True, key="chart_source",
            captions=[f"{len(df):,} rows", f"{len(filtered):,} rows"],
        )
        if source == "Filtered data":
            df = filtered
    if df.empty:
        st.info("The selected data has no rows. Change the filter to build a chart.",
                icon=":material/search_off:")
        return

    kinds = {c: column_kind(df[c]) for c in df.columns}
    by_kind = lambda *k: [c for c, kind in kinds.items() if kind in k]  # noqa: E731
    numeric, dates = by_kind("numeric"), by_kind("datetime")
    categories = by_kind("categorical", "boolean")
    color_options = [c for c in categories if df[c].nunique() <= MAX_COLOR_GROUPS]

    chart_type = st.segmented_control(
        "Chart type", list(CHART_LABELS), format_func=CHART_LABELS.get,
        default="bar", key="chart_type",
    ) or "bar"

    # Column choices depend on the chart type, so only valid options are offered.
    x_options, y_options, y_label = {
        "bar": (categories + dates + numeric, [COUNT, *numeric], "Value (y)"),
        "line": (dates + numeric + categories, numeric, "Value (y)"),
        "scatter": (numeric + dates, numeric, "Y axis"),
        "histogram": (numeric + dates, [], ""),
        "box": (numeric, [NONE, *categories], "Split by"),
        "pie": (categories, [COUNT, *numeric], "Value"),
    }[chart_type]
    x_label = {"histogram": "Column", "box": "Values", "pie": "Slices"}.get(chart_type, "X axis")

    if not x_options or (chart_type in ("line", "scatter") and not y_options):
        st.info("This dataset has no suitable columns for this chart type.", icon=":material/info:")
        return

    with st.container(border=True, key="card_chart_settings"):
        c1, c2, c3, c4 = st.columns(4)
        x = c1.selectbox(x_label, x_options, key=f"chart_x_{chart_type}")
        y = None
        if y_options:
            choices = [o for o in y_options if o != x]
            y = c2.selectbox(y_label, choices, key=f"chart_y_{chart_type}")
            y = None if y in (NONE, COUNT) else y
        color = None
        if chart_type != "pie":
            color = c3.selectbox("Color by", [NONE, *[c for c in color_options if c not in (x, y)]],
                                 key=f"chart_color_{chart_type}")
            color = None if color == NONE else color
        aggregation, frequency = "sum", None
        if chart_type in ("bar", "line") and y is not None:
            aggregation = c4.selectbox("Combine rows by", CHART_AGGREGATIONS, key="chart_agg")
            if x in dates and color is None:
                frequency = st.segmented_control(
                    "Group dates by", list(FREQUENCIES), default="month", key="chart_freq",
                    format_func=str.title,
                )
        title = st.text_input("Title (optional)", key="chart_title", placeholder="Automatic title")

    try:
        if frequency:
            # Time grouping uses the tested aggregation tool; the chart only displays it.
            data = aggregate_by_time(df, x, y, frequency, aggregation)
            fig = create_chart(data, chart_type, "period", data.columns[-1],
                               title=title or f"{y} ({aggregation}) per {frequency}")
        else:
            fig = create_chart(df, chart_type, x, y, color=color, title=title or None,
                               aggregation=aggregation)
    except ToolError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    show_figure(fig, height=480, key="builder_chart")
    chart_download_menu(fig, key="builder")
