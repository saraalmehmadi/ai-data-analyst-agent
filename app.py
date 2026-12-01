"""AI Data Analyst Agent - Streamlit app.

Run with:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Loads GEMINI_API_KEY into the environment. The key is never displayed or logged.
load_dotenv(Path(__file__).resolve().parent / ".env")

from tools import check_structure  # noqa: E402
from ui import history  # noqa: E402
from ui.assistant import render_assistant, render_saved_conversation  # noqa: E402
from ui.chart_builder import render_chart_builder  # noqa: E402
from ui.datasets import render_my_datasets, render_settings  # noqa: E402
from ui.explore import render_overview, render_preview, render_quality, render_statistics  # noqa: E402
from ui.filters import render_filters  # noqa: E402
from ui.home import render_home  # noqa: E402
from ui.state import get_df, init_library  # noqa: E402
from ui.theme import LOGO, apply_theme, page_header  # noqa: E402

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

# view key -> (title, sidebar icon, header icon, header tone, description).
# The AI Assistant is the default view.
VIEWS = {
    "assistant": ("AI Assistant", ":material/forum:", "sparkle", "indigo",
                  "Ask questions in English or Arabic"),
    "overview": ("Overview", ":material/space_dashboard:", "grid", "sky", "Shape and columns"),
    "data": ("Data", ":material/table:", "table", "teal", "Browse, sort, and search rows"),
    "quality": ("Data quality", ":material/rule:", "shield", "teal", "Missing values, duplicates, outliers"),
    "statistics": ("Statistics", ":material/functions:", "sigma", "amber",
                   "Summaries, breakdowns, correlations"),
    "filter": ("Filter", ":material/filter_list:", "funnel", "rose", "Narrow down the rows"),
    "charts": ("Charts", ":material/bar_chart:", "bars", "indigo", "Build interactive charts"),
}


@st.cache_data(show_spinner=False, max_entries=5)
def _structure_warnings(dataset_id: str, _df) -> list[str]:
    return check_structure(_df)["warnings"]


def _set_view(view: str) -> None:
    st.session_state["view"] = view


def _section(label: str, key: str, expanded: bool = True):
    """Collapsible sidebar section. The "pref_" key keeps its state across dataset changes."""
    return st.expander(label, expanded=expanded, key=f"pref_section_{key}")


def render_sidebar() -> None:
    df = get_df()
    with st.sidebar:
        st.markdown(f'<div class="brand">{LOGO}<b>Data Analyst</b><span class="tag">AI</span></div>',
                    unsafe_allow_html=True)
        st.button("New chat", icon=":material/add_comment:", type="primary", width="stretch",
                  key="new_chat", on_click=history.new_chat, disabled=df is None,
                  help="Start a new conversation on the active dataset.")

        if df is not None:
            current = st.session_state.setdefault("view", "assistant")
            with _section("Workspace", "workspace"):
                for view, (title, icon, *_) in VIEWS.items():
                    st.button(title, icon=icon, key=f"nav_{view}", width="stretch",
                              type="primary" if view == current else "tertiary",
                              on_click=_set_view, args=(view,))

        with _section("My datasets", "datasets"):
            render_my_datasets()
        if (error := st.session_state.pop("load_error", None)) is not None:
            st.error(error, icon=":material/error:")

        with _section("Recent chats", "chats"):
            history.render_recent_chats()

        render_settings()


def render_workspace() -> None:
    df = get_df()
    dataset_id = st.session_state["dataset_id"]
    name = st.session_state["dataset_name"]
    view = st.session_state.get("view", "assistant")
    title, _, header_icon, tone, description = VIEWS[view]
    sheet = st.session_state.get("dataset_sheet")
    if view == "assistant":
        # The dataset is shown in the context bar above the conversation.
        page_header(title, history.current_title() or "New conversation", header_icon, tone)
    else:
        page_header(title, f"{description} · {name}" + (f" · {sheet}" if sheet else ""),
                    header_icon, tone)

    if view == "assistant":
        saved = history.viewing_conversation()
        if saved:
            render_saved_conversation(saved, dataset_loaded=True)
        else:
            render_assistant(df, dataset_id, name)
    elif view == "overview":
        render_overview(df, dataset_id, _structure_warnings(dataset_id, df))
    elif view == "data":
        render_preview(df)
    elif view == "quality":
        render_quality(df, dataset_id)
    elif view == "statistics":
        render_statistics(df, dataset_id)
    elif view == "filter":
        render_filters(df)
    elif view == "charts":
        render_chart_builder(df)


def render_saved_without_dataset(conversation: dict) -> None:
    page_header("Saved conversation", conversation["title"], "chat", "indigo")
    render_saved_conversation(conversation, dataset_loaded=False)


init_library()  # lists datasets saved on this computer (only if saving was enabled)
if get_df() is not None:
    history.resume_waiting_conversation()  # continue a saved chat once its dataset is loaded
render_sidebar()
if get_df() is None:
    saved = history.viewing_conversation()
    if saved:
        render_saved_without_dataset(saved)
    else:
        render_home()
else:
    render_workspace()
