"""Filter builder: turns form inputs into structured conditions for tools.filter_data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from tools import ToolError, filter_data
from tools.utils import column_kind

from .format import display_table

OPERATOR_LABELS = {
    "==": "equals", "!=": "does not equal", ">": "greater than", ">=": "at least",
    "<": "less than", "<=": "at most", "between": "between", "in": "is one of",
    "not_in": "is not one of", "contains": "contains text", "is_null": "is missing",
    "not_null": "is not missing",
}
OPERATORS_BY_KIND = {
    "numeric": ["==", "!=", ">", ">=", "<", "<=", "between", "is_null", "not_null"],
    "datetime": ["==", "!=", ">", ">=", "<", "<=", "between", "is_null", "not_null"],
    "categorical": ["==", "!=", "in", "not_in", "contains", "is_null", "not_null"],
    "boolean": ["==", "!=", "is_null", "not_null"],
}
MAX_OPTIONS = 500  # largest number of distinct values offered in a dropdown


def render_filters(df: pd.DataFrame) -> None:
    st.session_state.setdefault("filter_ids", [0])
    st.session_state.setdefault("next_filter_id", 1)

    st.caption("Build conditions, then apply them. The filtered data can be used in the chart builder.")
    conditions, complete = [], True
    for filter_id in list(st.session_state["filter_ids"]):
        with st.container(border=True, key=f"card_filter_{filter_id}"):
            condition = _condition_row(df, filter_id)
        if condition is None:
            complete = False
        else:
            conditions.append(condition)

    c1, c2, c3, c4 = st.columns([1.3, 2.2, 1.2, 1.2])
    c1.button("Add condition", icon=":material/add:", on_click=_add_filter, width="stretch")
    match = c2.segmented_control(
        "Match", ["all", "any"], default="all", key="filter_match", label_visibility="collapsed",
        format_func=lambda m: "Match all conditions" if m == "all" else "Match any condition",
    ) or "all"
    apply = c3.button("Apply", type="primary", icon=":material/filter_alt:", width="stretch")
    c4.button("Reset", icon=":material/restart_alt:", on_click=_reset_filters, width="stretch")

    if apply:
        if not complete:
            st.warning("Complete every condition (or remove it) before applying.", icon=":material/warning:")
        else:
            try:
                st.session_state["filtered_df"] = filter_data(df, conditions, match)
                st.session_state["filter_summary"] = _describe(conditions, match)
            except ToolError as exc:
                st.error(str(exc), icon=":material/error:")

    filtered = st.session_state.get("filtered_df")
    if filtered is None:
        return
    st.divider()
    st.markdown(f"**{len(filtered):,} of {len(df):,} rows match** · {st.session_state['filter_summary']}")
    if filtered.empty:
        st.info("No rows match these conditions. Try loosening a condition.", icon=":material/search_off:")
        return
    st.dataframe(display_table(filtered), width="stretch", height=380)
    st.download_button(
        "Download filtered CSV", filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_data.csv", mime="text/csv", icon=":material/download:",
    )


def _condition_row(df: pd.DataFrame, filter_id: int) -> dict | None:
    """Draw one condition; return it as a dict, or None if the value is incomplete."""
    c1, c2, c3, c4 = st.columns([2.2, 1.8, 3, 0.5], vertical_alignment="bottom")
    column = c1.selectbox("Column", list(df.columns), key=f"f_col_{filter_id}")
    kind = column_kind(df[column])
    operator = c2.selectbox("Condition", OPERATORS_BY_KIND[kind], key=f"f_op_{filter_id}",
                            format_func=OPERATOR_LABELS.get)
    c4.button("", icon=":material/close:", key=f"f_del_{filter_id}", help="Remove condition",
              on_click=_remove_filter, args=(filter_id,))

    with c3:
        value = _value_input(df[column], kind, operator, f"f_val_{filter_id}_{column}_{operator}")
    if operator in ("is_null", "not_null"):
        return {"column": column, "operator": operator}
    if value is None or value == [] or value == "":
        return None
    return {"column": column, "operator": operator, "value": value}


def _value_input(series: pd.Series, kind: str, operator: str, key: str):
    if operator in ("is_null", "not_null"):
        st.caption("No value needed.")
        return None

    if kind == "numeric":
        if operator == "between":
            low, high = st.columns(2)
            a = low.number_input("From", value=None, key=key + "_a", placeholder="Min")
            b = high.number_input("To", value=None, key=key + "_b", placeholder="Max")
            return None if a is None or b is None else [a, b]
        return st.number_input("Value", value=None, key=key, placeholder="Enter a number")

    if kind == "datetime":
        if operator == "between":
            low, high = st.columns(2)
            a = low.date_input("From", value=None, key=key + "_a")
            b = high.date_input("To", value=None, key=key + "_b")
            return None if a is None or b is None else [a.isoformat(), b.isoformat()]
        day = st.date_input("Date", value=None, key=key)
        return None if day is None else day.isoformat()

    if operator == "contains":
        return st.text_input("Text", key=key, placeholder="Type text to search").strip()

    options = sorted(series.dropna().unique().tolist(), key=str)[:MAX_OPTIONS]
    if operator in ("in", "not_in"):
        return st.multiselect("Values", options, key=key, placeholder="Choose values")
    return st.selectbox("Value", options, index=None, key=key, placeholder="Choose a value")


def _describe(conditions: list[dict], match: str) -> str:
    parts = []
    for c in conditions:
        text = f"{c['column']} {OPERATOR_LABELS[c['operator']]}"
        if "value" in c:
            value = c["value"]
            text += " " + (" and ".join(map(str, value)) if c["operator"] == "between"
                           else ", ".join(map(str, value)) if isinstance(value, list) else str(value))
        parts.append(text)
    return f" {'AND' if match == 'all' else 'OR'} ".join(parts)


def _add_filter() -> None:
    st.session_state["filter_ids"].append(st.session_state["next_filter_id"])
    st.session_state["next_filter_id"] += 1


def _remove_filter(filter_id: int) -> None:
    ids = st.session_state["filter_ids"]
    if filter_id in ids:
        ids.remove(filter_id)
    if not ids:
        _add_filter()


def _reset_filters() -> None:
    for key in [k for k in st.session_state if str(k).startswith("f_")]:
        del st.session_state[key]
    st.session_state["filter_ids"] = [st.session_state.get("next_filter_id", 1)]
    st.session_state["next_filter_id"] = st.session_state["filter_ids"][0] + 1
    st.session_state.pop("filtered_df", None)
    st.session_state.pop("filter_summary", None)
