"""Sidebar sections: My Datasets and Settings & Privacy."""

from __future__ import annotations

import html

import streamlit as st

from . import history, state

KIND_ICONS = {"csv": ":material/description:", "xlsx": ":material/table_view:"}


def _short_id(entry: dict) -> str:
    return entry["id"][:12]


def _meta(entry: dict, active: bool = False) -> str:
    parts = (["Active"] if active else []) + [entry["kind"].upper()]
    if entry["rows"] is not None:
        parts.append(f"{entry['rows']:,} rows · {entry['cols']} cols")
    else:
        parts.append(f"{entry['size'] / 1024:,.0f} KB")
    if entry["kind"] == "xlsx" and entry["sheet"]:
        parts.append(entry["sheet"])
    if entry["saved"]:
        parts.append("saved")
    return " · ".join(parts)


def render_my_datasets() -> None:
    entries = sorted(state.library().values(), key=lambda e: e["added"], reverse=True)
    active_id = st.session_state.get(state.ACTIVE_KEY)
    for entry in entries:
        _dataset_row(entry, entry["id"] == active_id)
    if len(entries) >= state.MAX_LIBRARY_FILES:
        st.caption(f"Up to {state.MAX_LIBRARY_FILES} datasets are kept; the oldest is replaced.")

    active = state.active_entry()
    if active and len(active["sheets"]) > 1:
        st.selectbox("Worksheet", active["sheets"], key=state.SHEET_KEY,
                     on_change=state.on_sheet_change,
                     help="Each worksheet is analysed separately; switching starts a new chat.")

    st.file_uploader("Add a CSV or Excel file", type=["csv", "xlsx"], key=state.uploader_key(),
                     on_change=state.on_upload,
                     help="CSV or .xlsx, up to 200 MB. The first row must hold column names.")
    st.button("Use sample dataset", icon=":material/dataset:", on_click=state.load_sample,
              type="tertiary", key="sample_button")


def _dataset_row(entry: dict, active: bool) -> None:
    sid = _short_id(entry)
    with st.container(gap="small", key=f"dataset_item_{sid}"):
        with st.container(horizontal=True, wrap=False, gap="small", vertical_alignment="center",
                          key=f"dataset_row_{sid}"):
            st.button(entry["name"], icon=KIND_ICONS.get(entry["kind"]), key=f"ds_{sid}",
                      type="primary" if active else "tertiary", width="stretch",
                      on_click=state.activate, args=(entry["id"],), help=entry["name"])
            with st.popover("", icon=":material/more_horiz:", type="tertiary"):
                st.caption(f"{entry['name']}  \n{_meta(entry, active)}")
                if active:
                    st.button("Close dataset", icon=":material/close:", key="clear_dataset",
                              on_click=state.clear_dataset, width="stretch")
                if state.dataset_store() is not None:
                    if entry["saved"]:
                        st.button("Delete saved copy", icon=":material/cloud_off:",
                                  key=f"unsave_{sid}", on_click=state.delete_saved_copy,
                                  args=(entry["id"],), width="stretch")
                    elif entry["data"] is not None:
                        st.button("Save on this computer", icon=":material/save:",
                                  key=f"save_{sid}", on_click=state.save_entry, args=(entry,),
                                  width="stretch")
                st.button("Remove from list", icon=":material/delete:", key=f"remove_{sid}",
                          on_click=state.remove_dataset, args=(entry["id"],), width="stretch")
        st.markdown(f'<div class="ds-meta{" active" if active else ""}" title="{html.escape(entry["name"])}">'
                    f'{html.escape(_meta(entry, active))}</div>', unsafe_allow_html=True)


def render_settings() -> None:
    with st.expander("Settings & privacy", icon=":material/tune:", key="pref_section_settings"):
        history.render_chat_settings()
        store = state.dataset_store()
        if store is None:
            st.caption("Saving datasets: off on this server (LOCAL_DATASET_STORAGE).")
        else:
            st.session_state.setdefault(state.SAVE_DATASETS_KEY, False)
            st.toggle("Save datasets on this computer", key=state.SAVE_DATASETS_KEY,
                      on_change=state.on_toggle_dataset_saving,
                      help="Off by default. When on, uploaded files are copied to the "
                           ".local_datasets folder so they can be reopened after a restart.")
            if store.list():
                st.button("Delete all saved datasets", icon=":material/delete_forever:",
                          key="delete_all_datasets", on_click=state.delete_all_saved_datasets,
                          width="stretch")
        st.markdown(
            '<div class="privacy-list">'
            "<b>Google Gemini</b> receives your questions, a column summary (names, types, a few "
            "example values), and calculated results. Full files are never sent.<br>"
            "<b>Chats</b> (if saved) stay on this computer: text, tool settings, and a dataset "
            "fingerprint.<br>"
            "<b>Datasets</b> stay in memory for this session. They are written to disk only if "
            "you turn on saving above.<br>"
            "On shared servers, local saving is turned off."
            "</div>",
            unsafe_allow_html=True,
        )
