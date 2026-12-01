"""Chat history: optional local persistence of conversations (SQLite).

Availability: environment variable LOCAL_CHAT_HISTORY (see ui/local_access.py).
"auto" (default) allows it only when the app is opened via localhost, because a
shared deployment has no user isolation.

Behaviour:
- New chat: starts an empty conversation; the current one stays in history.
- Clear chat: erases the current conversation (also from history).
- Delete: removes a saved conversation from history.
- A saved conversation is continued only on a dataset with the same fingerprint
  (file content + worksheet). If that dataset is in My Datasets it is reconnected
  automatically; otherwise the conversation opens read-only.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st

from agent import ConversationMemory
from storage import ChatStore

from . import state
from .local_access import local_feature_allowed

logger = logging.getLogger(__name__)

DEFAULT_DB = Path(__file__).resolve().parent.parent / ".chat_history" / "history.db"
SAVE_KEY = "pref_save_history"            # survives dataset changes (pref_ prefix)
VIEW_KEY = "keep_viewing_conversation"    # read-only conversation waiting for its dataset

DISCLOSURE = ("Saved only on this computer (.chat_history folder): conversation titles, your "
              "questions, the answers, tool settings (column names and filter values), and a "
              "dataset fingerprint. No file contents or table data.")


def history_available() -> bool:
    return local_feature_allowed("LOCAL_CHAT_HISTORY")


@st.cache_resource(show_spinner=False)
def _open_store(path: str) -> ChatStore | None:
    try:
        return ChatStore(path)
    except (sqlite3.Error, OSError):
        logger.exception("Chat history database could not be opened")
        return None


def get_store() -> ChatStore | None:
    if not history_available():
        return None
    return _open_store(os.environ.get("CHAT_HISTORY_DB") or str(DEFAULT_DB))


def saving_enabled() -> bool:
    return get_store() is not None and st.session_state.get(SAVE_KEY, True)


# ---------------------------------------------------------------------------
# Conversation lifecycle
# ---------------------------------------------------------------------------

def new_chat() -> None:
    """Start an empty conversation. Saved conversations are not touched."""
    st.session_state["chat_messages"] = []
    for key in ("conversation_id", "pending_question", VIEW_KEY):
        st.session_state.pop(key, None)
    if "agent_memory" in st.session_state:
        st.session_state["agent_memory"].reset()
    st.session_state["view"] = "assistant"


def clear_chat() -> None:
    """Erase the current conversation, including its saved copy."""
    conversation_id = st.session_state.get("conversation_id")
    store = get_store()
    if conversation_id and store:
        store.delete(conversation_id)
    new_chat()


def delete_conversation(conversation_id: str) -> None:
    store = get_store()
    if store:
        store.delete(conversation_id)
    if conversation_id in (st.session_state.get("conversation_id"), st.session_state.get(VIEW_KEY)):
        new_chat()
    st.toast("Conversation deleted", icon=":material/delete:")


def rename_conversation(conversation_id: str) -> None:
    store = get_store()
    title = st.session_state.get(f"rename_{conversation_id}", "")
    if not store:
        return
    try:
        store.rename(conversation_id, title)
        st.toast("Conversation renamed", icon=":material/check_circle:")
    except ValueError as exc:
        st.toast(str(exc), icon=":material/error:")


def open_conversation(conversation_id: str) -> None:
    """Continue the conversation on its own dataset.

    1. Its dataset is active: continue.
    2. Its dataset (same fingerprint) is in My Datasets: switch to it, then continue.
    3. Otherwise: open read-only until the matching file is loaded.
    """
    store = get_store()
    conversation = store.get(conversation_id) if store else None
    if conversation is None:
        return
    fingerprint = conversation["fingerprint"]
    if fingerprint != st.session_state.get("dataset_fingerprint"):
        match = state.find_by_fingerprint(fingerprint)
        if match:
            state.activate(*match)
    if fingerprint == st.session_state.get("dataset_fingerprint"):
        _restore(conversation)
    else:
        new_chat()
        st.session_state[VIEW_KEY] = conversation_id
    st.session_state["view"] = "assistant"


def dataset_available(conversation: dict) -> bool:
    return (conversation["fingerprint"] == st.session_state.get("dataset_fingerprint")
            or state.find_by_fingerprint(conversation["fingerprint"]) is not None)


def resume_waiting_conversation() -> None:
    """After a dataset is loaded: continue the read-only conversation if it now matches."""
    conversation = viewing_conversation()
    if conversation and conversation["fingerprint"] == st.session_state.get("dataset_fingerprint"):
        _restore(conversation)


def viewing_conversation() -> dict | None:
    conversation_id = st.session_state.get(VIEW_KEY)
    if not conversation_id:
        return None
    store = get_store()
    conversation = store.get(conversation_id) if store else None
    if conversation is None:
        st.session_state.pop(VIEW_KEY, None)
    return conversation


def close_viewing() -> None:
    st.session_state.pop(VIEW_KEY, None)


def _restore(conversation: dict) -> None:
    # Only reached when the fingerprints match, so the context belongs to this dataset.
    st.session_state["chat_messages"] = [{**m, "artifacts": None} for m in conversation["messages"]]
    st.session_state["agent_memory"] = ConversationMemory.from_dict(
        conversation["memory"], st.session_state["dataset_id"])
    st.session_state["conversation_id"] = conversation["id"]
    st.session_state.pop(VIEW_KEY, None)


def save_turn(question: str, user_message: dict, assistant_message: dict,
              memory: ConversationMemory) -> None:
    """Append a question/answer pair to the current saved conversation (if enabled)."""
    if not saving_enabled() or assistant_message.get("error"):
        return
    store = get_store()
    try:
        conversation_id = st.session_state.get("conversation_id")
        if not conversation_id:
            conversation_id = store.create(
                question, st.session_state.get("dataset_name"), st.session_state.get("dataset_sheet"),
                st.session_state["dataset_fingerprint"])
            st.session_state["conversation_id"] = conversation_id
        store.add_messages(conversation_id, [user_message, assistant_message], memory.to_dict())
    except sqlite3.Error:
        logger.exception("Could not save the conversation")
        st.toast("The conversation could not be saved locally.", icon=":material/error:")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

RECENT_LIMIT = 6


def render_recent_chats() -> None:
    """Compact list of saved conversations (the active one is highlighted)."""
    store = get_store()
    if store is None:
        st.caption("Chat history is off on this server.")
        return
    conversations = store.list(30)
    if not conversations:
        st.caption("Saved conversations will appear here." if saving_enabled()
                   else "Saving chats is turned off (Settings & Privacy).")
        return
    current = st.session_state.get("conversation_id") or st.session_state.get(VIEW_KEY)
    for conv in conversations[:RECENT_LIMIT]:
        _conversation_row(conv, active=conv["id"] == current)
    if len(conversations) > RECENT_LIMIT:
        with st.expander(f"Older chats ({len(conversations) - RECENT_LIMIT})"):
            for conv in conversations[RECENT_LIMIT:]:
                _conversation_row(conv, active=conv["id"] == current)


def render_chat_settings() -> None:
    """Chat-history switch for the Settings & Privacy section."""
    if get_store() is None:
        st.caption("Chat history: off on this server (LOCAL_CHAT_HISTORY).")
        return
    st.session_state.setdefault(SAVE_KEY, True)
    st.toggle("Save chats on this computer", key=SAVE_KEY, help=DISCLOSURE)


def _conversation_row(conv: dict, active: bool) -> None:
    loaded = dataset_available(conv)
    when = datetime.fromtimestamp(conv["updated_at"]).strftime("%d %b %H:%M")
    source = conv["dataset_name"] + (f" · {conv['sheet']}" if conv["sheet"] else "")
    with st.container(horizontal=True, wrap=False, gap="small", vertical_alignment="center",
                      key=f"history_row_{conv['id']}"):
        st.button(conv["title"], key=f"conv_{conv['id']}", on_click=open_conversation,
                  args=(conv["id"],), type="primary" if active else "tertiary", width="stretch",
                  help=f"{conv['title']} · {source} · {when}"
                       + ("" if loaded else " · dataset not available (read-only)"))
        with st.popover("", icon=":material/more_horiz:", type="tertiary"):
            st.text_input("Rename", value=conv["title"], key=f"rename_{conv['id']}", max_chars=60)
            st.button("Save name", key=f"save_name_{conv['id']}", on_click=rename_conversation,
                      args=(conv["id"],), icon=":material/edit:", width="stretch")
            st.button("Delete conversation", key=f"delete_{conv['id']}", on_click=delete_conversation,
                      args=(conv["id"],), icon=":material/delete:", width="stretch")
            st.caption(f"{source} · {when}")


def current_title() -> str | None:
    """Title of the open conversation (for the page header), if it is saved."""
    conversation_id = st.session_state.get("conversation_id")
    store = get_store()
    if not conversation_id or store is None:
        return None
    conversation = store.get(conversation_id)
    return conversation["title"] if conversation else None
