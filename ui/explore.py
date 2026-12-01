"""Overview, data preview, data quality, and statistics sections.

All numbers come from the tested functions in the `tools` package; this module
only arranges them on screen.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from tools import (
    AGGREGATIONS,
    ToolError,
    aggregate_data,
    check_data_quality,
    correlation_matrix,
    create_chart,
    describe_categorical,
    describe_numeric,
    get_dataset_overview,
)

from tools.utils import is_identifier, measure_columns

from .format import display_table, format_cells
from .theme import DIVERGING, show_figure


# Cached per dataset: `dataset_id` is the cache key, `_df` is not hashed.
@st.cache_data(show_spinner=False, max_entries=5)
def _overview(dataset_id: str, _df: pd.DataFrame) -> dict:
    return get_dataset_overview(_df)


@st.cache_data(show_spinner=False, max_entries=5)
def _quality(dataset_id: str, _df: pd.DataFrame) -> dict:
    return check_data_quality(_df)


def _columns_of_kind(overview: dict, *kinds: str) -> list[str]:
    return [c["name"] for c in overview["column_details"] if c["kind"] in kinds]


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def render_overview(df: pd.DataFrame, dataset_id: str, warnings: list[str] | None = None) -> None:
    overview = _overview(dataset_id, df)
    quality = _quality(dataset_id, df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", icon=":material/table_rows:", value=f"{overview['rows']:,}")
    c2.metric("Columns", icon=":material/view_column:", value=overview["columns"])
    c3.metric("Missing cells", icon=":material/help_outline:", value=f"{quality['total_missing_cells']:,}")
    c4.metric("Duplicate rows", icon=":material/content_copy:", value=f"{quality['duplicate_rows']:,}")

    if warnings:
        st.warning("**Check the file structure before analysing:**\n"
                   + "\n".join(f"- {w}" for w in warnings), icon=":material/warning:")

    kinds = pd.Series([c["kind"] for c in overview["column_details"]]).value_counts()
    st.caption(
        "  ·  ".join(f"{count} {kind}" for kind, count in kinds.items())
        + f"  ·  {overview['memory_kb']:,} KB in memory"
    )

    st.subheader("Columns")
    table = pd.DataFrame(overview["column_details"])
    table["examples"] = table["examples"].apply(lambda values: ", ".join(map(str, values)))
    table["kind"] = [
        "identifier" if is_identifier(df, name) and kind != "datetime" else kind
        for name, kind in zip(table["name"], table["kind"])
    ]
    st.dataframe(
        table[["name", "kind", "dtype", "non_null", "missing", "unique", "examples"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Column", "kind": "Kind", "dtype": "Type", "non_null": "Non-null",
            "missing": "Missing", "unique": "Unique", "examples": "Example values",
        },
    )


# ---------------------------------------------------------------------------
# Data preview
# ---------------------------------------------------------------------------

def render_preview(df: pd.DataFrame) -> None:
    columns = st.multiselect(
        "Columns to show", list(df.columns), default=list(df.columns), key="preview_columns",
        placeholder="Choose columns",
    )
    if not columns:
        st.info("Select at least one column to preview the data.", icon=":material/info:")
        return
    st.caption(f"{len(df):,} rows. Click a column header to sort; use the toolbar to search or download.")
    st.dataframe(display_table(df[columns]), width="stretch", height=460)


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------

def render_quality(df: pd.DataFrame, dataset_id: str) -> None:
    report = _quality(dataset_id, df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Issues", icon=":material/report:", value=len(report["issues"]))
    c2.metric("Incomplete columns", icon=":material/rule:", value=len(report["missing_by_column"]),
              help="Columns with at least one missing value")
    c3.metric("Duplicate rows", icon=":material/content_copy:", value=report["duplicate_rows"],
              help="Duplicate rows")
    c4.metric("Outlier columns", icon=":material/scatter_plot:", value=len(report["outliers"]),
              help="Numeric columns with potential outliers (IQR method)")

    if report["is_clean"]:
        st.success("No data quality issues detected.", icon=":material/verified:")
        return

    with st.container(border=True, key="card_issues"):
        st.markdown("**:material/checklist: Summary of issues**")
        for issue in report["issues"]:
            st.markdown(f"- {issue}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Missing values by column**")
        if report["missing_by_column"]:
            missing = pd.DataFrame(
                [{"column": col, **info} for col, info in report["missing_by_column"].items()]
            )
            st.dataframe(
                missing, hide_index=True, width="stretch",
                column_config={
                    "column": "Column", "count": "Missing",
                    "percent": st.column_config.ProgressColumn(
                        "% missing", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
        else:
            st.caption("No missing values.")
    with right:
        st.markdown("**Potential outliers (IQR method)**")
        if report["outliers"]:
            outliers = pd.DataFrame([
                {"column": col, "outliers": info["outlier_count"],
                 "lower bound": info["lower_bound"], "upper bound": info["upper_bound"]}
                for col, info in report["outliers"].items()
            ])
            st.dataframe(display_table(outliers), hide_index=True, width="stretch")
        else:
            st.caption("No outliers detected.")

    if report["empty_columns"] or report["constant_columns"]:
        st.caption(
            f"Empty columns: {', '.join(report['empty_columns']) or 'none'}  ·  "
            f"Constant columns: {', '.join(report['constant_columns']) or 'none'}"
        )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def render_statistics(df: pd.DataFrame, dataset_id: str) -> None:
    overview = _overview(dataset_id, df)
    numeric = measure_columns(df)
    identifiers = [c for c in _columns_of_kind(overview, "numeric") if c not in numeric]
    categorical = _columns_of_kind(overview, "categorical", "boolean")

    st.subheader("Numeric summary")
    if numeric:
        stats = pd.DataFrame.from_dict(describe_numeric(df), orient="index")
        st.dataframe(format_cells(stats), width="stretch")
        if identifiers:
            st.caption(f"Identifier columns are excluded: {', '.join(identifiers)}.")
    else:
        st.info("This dataset has no numeric columns.", icon=":material/info:")

    st.subheader("Category breakdown")
    if categorical:
        column = st.selectbox("Column", categorical, key="stats_category")
        result = describe_categorical(df, column, top_n=15)
        left, right = st.columns([2, 3])
        with left:
            st.dataframe(pd.DataFrame(result["top_values"]), hide_index=True, width="stretch")
            st.caption(f"{result['unique']} unique values · {result['missing']} missing · "
                       f"{result['other_count']} rows in other values")
        with right:
            top = df[df[column].isin([v["value"] for v in result["top_values"]])]
            fig = create_chart(top, "bar", column, title=f"Most common values: {column}")
            fig.update_xaxes(categoryorder="total descending")
            show_figure(fig, height=340)
    else:
        st.info("This dataset has no text or category columns.", icon=":material/info:")

    st.subheader("Correlations")
    if len(numeric) >= 2:
        method = st.segmented_control(
            "Method", ["pearson", "spearman", "kendall"], default="pearson",
            format_func=str.title, key="corr_method",
        ) or "pearson"
        result = correlation_matrix(df, method=method)
        left, right = st.columns([3, 2])
        with left:
            matrix = pd.DataFrame(result["matrix"]).astype(float)
            fig = px.imshow(matrix, zmin=-1, zmax=1, text_auto=".2f",
                            color_continuous_scale=DIVERGING, aspect="auto")
            show_figure(fig, height=380)
        with right:
            st.markdown("**Strongest relationships**")
            pairs = pd.DataFrame(result["strongest_pairs"][:10])
            if pairs.empty:
                st.caption("No correlations could be computed.")
            else:
                st.dataframe(pairs, hide_index=True, width="stretch")
    else:
        st.info("Correlations need at least two numeric columns.", icon=":material/info:")

    st.subheader("Group and aggregate")
    _render_group_by(df, numeric)


def _render_group_by(df: pd.DataFrame, numeric: list[str]) -> None:
    c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
    group_by = c1.multiselect("Group by", list(df.columns), key="agg_group_by",
                              placeholder="Choose one or more columns")
    value = c2.selectbox("Value", ["(count rows)", *numeric], key="agg_value")
    aggregation = c3.selectbox("Aggregation", AGGREGATIONS, key="agg_function",
                               disabled=value == "(count rows)")
    top_n = c4.number_input("Top", min_value=1, value=20, step=1, key="agg_top")
    if not group_by:
        st.caption("Choose a column to group by, for example a region or product.")
        return
    try:
        if value == "(count rows)":
            result = aggregate_data(df, group_by, aggregation="count", top_n=int(top_n))
        else:
            result = aggregate_data(df, group_by, value, aggregation, top_n=int(top_n))
    except ToolError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    st.dataframe(display_table(result), hide_index=True, width="stretch")
