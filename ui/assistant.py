"""AI Assistant chat: Gemini answers questions by calling the registered analysis tools."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from agent import ConversationMemory, DataAnalystAgent, build_schema_summary, create_client
from agent.gemini_agent import message
from agent.grounding import reply_language
from agent.tool_registry import replay_tool_calls
from tools import check_structure
from tools.structure import is_malformed_name

from . import history, state
from .downloads import chart_download_menu
from .format import display_table, format_cells, format_number
from .theme import icon, icon_tile, show_figure, thinking_html

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/auto_awesome:"
CAUTION = ("This file looks like a report or dashboard rather than a flat table. Figures are "
           "calculated from its cells as they are and may include total rows.")


@st.cache_resource(show_spinner=False)
def _get_agent() -> DataAnalystAgent | None:
    """One stateless agent shared by all sessions; memory is stored per session."""
    client = create_client()
    return DataAnalystAgent(client) if client else None


def _memory(dataset_id: str) -> ConversationMemory:
    memory = st.session_state.setdefault("agent_memory", ConversationMemory())
    if memory.dataset_id != dataset_id:
        # Never carry a conversation or its context over to another dataset.
        memory.ensure_dataset(dataset_id)
        st.session_state["chat_messages"] = []
        st.session_state.pop("conversation_id", None)
    return memory


def clear_chat() -> None:
    """Erase the current conversation (and its saved copy). UI filters are not touched."""
    history.clear_chat()


STRUCTURE_QUESTIONS = [
    "Are there any data quality issues?",
    "Describe the structure of this dataset",
    "Which columns have missing values?",
    "وش المشاكل في هيكل البيانات؟",
]


def suggested_questions(df: pd.DataFrame) -> list[str]:
    """A few starter questions built from the dataset's own, well-named columns.

    Columns with missing or malformed headers, identifiers, and constant columns are
    never used. If the file does not look like a clean table, only data quality and
    structure questions are suggested.
    """
    if not check_structure(df)["flat_table"]:
        return STRUCTURE_QUESTIONS
    schema = [c for c in build_schema_summary(df)["columns"]
              if not is_malformed_name(c["name"]) and c["unique"] >= 2]
    measures = [c["name"] for c in schema if c["role"] == "measure"]
    dims = [c["name"] for c in schema if c["role"] == "dimension" and c["unique"] <= 30]
    dates = [c["name"] for c in schema if c["role"] == "date"]
    if not measures and not dims:
        return STRUCTURE_QUESTIONS
    questions = []
    if measures and dims:
        questions.append(f"Which {dims[0]} has the highest total {measures[0]}?")
    if len(measures) >= 2 and dims:
        questions.append(f"Compare total {measures[0]} and {measures[1]} by {dims[0]}")
    elif measures and dates:
        questions.append(f"Show the monthly {measures[0]} trend")
    questions.append("Are there any data quality issues?")
    if measures and dims:
        questions.append(f"وش متوسط {measures[0]} لكل {dims[-1]}؟")
    else:
        questions.append("لخص لي البيانات")
    return questions[:4]


# ---------------------------------------------------------------------------
# Live chat
# ---------------------------------------------------------------------------

def render_assistant(df: pd.DataFrame, dataset_id: str, dataset_name: str) -> None:
    agent = _get_agent()
    memory = _memory(dataset_id)
    messages = st.session_state.setdefault("chat_messages", [])

    if agent is None:
        st.warning(message("no_key"), icon=":material/key_off:")

    # Compact context bar: which data this conversation uses.
    with st.container(horizontal=True, wrap=False, vertical_alignment="center", key="chat_toolbar"):
        st.markdown(_context_bar(df, dataset_name), unsafe_allow_html=True)
        if messages:
            st.button("Clear chat", icon=":material/delete_sweep:", on_click=clear_chat,
                      type="tertiary", key="clear_chat",
                      help="Erase this conversation, including its saved copy.")

    # Scrollable conversation that follows new answers, so the input never covers them.
    chat_area = st.container(height=560, autoscroll=True, border=False, key="chat_scroll")
    with chat_area:
        if messages:
            for index, msg in enumerate(messages):
                _render_message(msg, index, df, last=index == len(messages) - 1)
        else:
            _render_welcome(df, dataset_name, agent)

    st.markdown(f'<p class="privacy-note">{_privacy_note()}</p>', unsafe_allow_html=True)
    # Called at the top level of the page, so Streamlit pins it to the bottom.
    typed = st.chat_input("Ask a question about your data...", disabled=agent is None,
                          key="chat_box")
    question = typed or st.session_state.pop("pending_question", None)
    if question and agent is not None:
        with chat_area:
            _answer(agent, question, df, memory, dataset_name)


def _context_bar(df: pd.DataFrame, dataset_name: str) -> str:
    sheet = st.session_state.get("dataset_sheet")
    chips = [f'<span class="chip strong" title="{html.escape(dataset_name)}">{icon("file", 14)}'
             f"<span>{html.escape(dataset_name)}</span></span>"]
    if sheet:
        chips.append(f'<span class="chip" title="Worksheet">{icon("table", 14)}'
                     f"<span>{html.escape(sheet)}</span></span>")
    chips.append(f'<span class="chip muted">{len(df):,} rows · {df.shape[1]} columns</span>')
    return f'<div class="context-bar">{"".join(chips)}</div>'


def _render_welcome(df: pd.DataFrame, dataset_name: str, agent) -> None:
    with st.container(key="chat_welcome"):
        st.markdown(
            f'<div class="chat-welcome">{icon_tile("sparkle", "indigo", 42)}<div>'
            f"<h3>Ask anything about {html.escape(dataset_name)}</h3>"
            "<p>Write in English or Arabic. Every number is calculated with tested tools, "
            "and tables or charts appear under each answer.</p></div></div>",
            unsafe_allow_html=True,
        )
        with st.container(horizontal=True, key="suggestions"):
            for i, question in enumerate(suggested_questions(df)):
                st.button(question, key=f"suggest_{i}", on_click=_ask_later, args=(question,),
                          icon=":material/north_east:", disabled=agent is None)


def _privacy_note() -> str:
    note = ("Questions, a column summary, and calculated results are sent to Google Gemini. "
            "The full file is not sent.")
    if history.saving_enabled():
        note += " Chats are saved on this computer (Settings & privacy)."
    return note


def _ask_later(question: str) -> None:
    st.session_state["pending_question"] = question


def _answer(agent, question, df, memory, dataset_name) -> None:
    messages = st.session_state["chat_messages"]
    user_message = {"role": "user", "content": question, "artifacts": []}
    messages.append(user_message)
    _render_message(user_message, len(messages) - 1, df)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        indicator = st.empty()
        indicator.markdown(thinking_html(), unsafe_allow_html=True)
        reply = agent.ask(question, df, memory, dataset_name,
                          ui_filtered_df=st.session_state.get("filtered_df"))
        indicator.empty()
    assistant_message = {
        "role": "assistant", "content": reply.text, "artifacts": reply.artifacts,
        "question": question,
        "error": reply.error, "unverified": reply.unverified_numbers,
        "language": reply.language, "caution": reply.data_caution,
        "tool_calls": reply.tool_calls,
    }
    messages.append(assistant_message)
    history.save_turn(question, user_message, assistant_message, memory)
    st.rerun()


def _retry(index: int) -> None:
    """Ask a failed question again: drop the failed pair and resend the question."""
    messages = st.session_state.get("chat_messages", [])
    if 0 < index < len(messages) and messages[index].get("error"):
        question = messages[index].get("question") or messages[index - 1]["content"]
        del messages[index - 1:index + 1]
        st.session_state["pending_question"] = question


def _render_message(msg: dict, index: int, df: pd.DataFrame | None, read_only: bool = False,
                    last: bool = False) -> None:
    is_user = msg["role"] == "user"
    rtl = reply_language(msg["content"]) == "Arabic"
    with st.chat_message(msg["role"], avatar=USER_AVATAR if is_user else ASSISTANT_AVATAR):
        with st.container(key=f"{'rtl' if rtl else 'ltr'}_{index}"):
            if msg.get("error"):
                st.warning(msg["content"], icon=":material/error:")
                if last and not read_only:
                    st.button("Retry", icon=":material/refresh:", key=f"retry_{index}",
                              on_click=_retry, args=(index,), type="secondary")
            else:
                st.markdown(msg["content"])
        if is_user:
            return
        if msg.get("caution"):
            st.caption(f":material/warning: {CAUTION}")
        if msg.get("unverified"):
            st.caption(f":material/info: Not matched to a calculation, verify before use: "
                       f"{', '.join(msg['unverified'])}")
        if read_only:
            if msg.get("tool_calls"):
                st.caption(":material/table_chart: Tables and charts are recalculated when the "
                           "matching dataset is loaded.")
            return
        if msg.get("artifacts") is None:
            # Restored from history: recalculate tables/charts from the saved tool calls.
            msg["artifacts"] = replay_tool_calls(df, msg.get("tool_calls"), msg.get("language", "English"))
        _render_artifacts(msg["artifacts"], index)
        if not msg.get("error"):
            charts = [a for a in msg["artifacts"] if a.kind == "chart"]
            with st.container(horizontal=True, gap="small", key=f"actions_{index}"):
                with st.popover("Copy", icon=":material/content_copy:", type="tertiary"):
                    st.caption("Use the copy icon in the box below.")
                    st.code(_plain_text(msg["content"]), language=None, wrap_lines=True)
                for j, chart in enumerate(charts):
                    label = "Download chart" if len(charts) == 1 else f"Download chart {j + 1}"
                    chart_download_menu(chart.data, key=f"chat_{index}_{j}", label=label)


def _render_artifacts(artifacts: list, index: int) -> None:
    """Metrics side by side (wrapping on small screens); each table/chart under its answer."""
    metrics = [a for a in artifacts if a.kind == "metric"]
    if metrics:
        with st.container(horizontal=True, wrap=True, gap="small", key=f"kpis_{index}"):
            for artifact in metrics:
                st.metric(artifact.title, format_number(artifact.data.get("value")), width=220)
    for j, artifact in enumerate(a for a in artifacts if a.kind != "metric"):
        key = f"{index}_{j}"
        if artifact.kind == "chart":
            show_figure(artifact.data, height=380, key=f"chat_chart_{key}")
            if artifact.note:
                st.caption(f":material/info: {artifact.note}")
        elif artifact.kind == "table":
            data = artifact.data.head(500)
            table = format_cells(data) if artifact.mixed_units else display_table(data)
            st.caption(artifact.title)
            st.dataframe(table, hide_index=True, width="stretch",
                         height=min(380, 40 + 35 * len(table)), key=f"chat_table_{key}")


# ---------------------------------------------------------------------------
# Read-only view of a saved conversation whose dataset is not loaded
# ---------------------------------------------------------------------------

def render_saved_conversation(conversation: dict, dataset_loaded: bool) -> None:
    source = conversation["dataset_name"] + (
        f" (worksheet “{conversation['sheet']}”)" if conversation["sheet"] else "")
    st.info(
        f"**Dataset needed to continue:** {source}. This conversation is read-only until the "
        "same file is loaded. An edited version will not match.",
        icon=":material/link_off:",
    )
    reconnect_key = f"uploader_reconnect_{st.session_state.get('uploader_version', 0)}"
    with st.container(horizontal=True, vertical_alignment="center", key="reconnect_bar"):
        st.file_uploader(f"Reconnect dataset ({conversation['dataset_name']})",
                         type=["csv", "xlsx"], key=reconnect_key, on_change=state.on_upload,
                         args=(reconnect_key,),
                         help="If the file matches, the conversation continues automatically.")
        if dataset_loaded:
            st.button("Back to the current chat", icon=":material/arrow_back:",
                      on_click=history.close_viewing, type="tertiary", key="close_viewing")
    if dataset_loaded:
        st.caption(f"The active dataset ({st.session_state.get('dataset_name')}) does not match "
                   "this conversation.")
    for index, msg in enumerate(conversation["messages"]):
        _render_message(msg, index, None, read_only=True)
    st.chat_input("Load the matching dataset to continue this conversation", disabled=True,
                  key="chat_box_readonly")


def _plain_text(markdown: str) -> str:
    """Answer text without markdown emphasis, for copying."""
    return re.sub(r"\*\*(.+?)\*\*", r"\1", markdown)
