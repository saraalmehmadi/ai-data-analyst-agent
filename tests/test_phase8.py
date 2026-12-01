"""Regression tests for the final UX polish: collapsible sidebar sections, clearing the
upload box, notifications, context bar, Retry for failed answers, and switching
datasets through the sidebar without widget or session-state errors."""

import hashlib
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
CSV_B = b"product,units\nA,1\nB,2\nC,3\n"


def _upload_script(data: bytes):
    import streamlit as st

    from ui import state

    class Upload:
        name = "b.csv"

        def getvalue(self):
            return data

    results = {}
    version = st.session_state.get("uploader_version", 0)
    st.session_state[state.uploader_key()] = Upload()
    state.on_upload()
    results["cleared"] = st.session_state.get("uploader_version", 0) == version + 1
    results["active"] = st.session_state["dataset_name"]
    results["in_library"] = len(state.library())
    st.session_state[state.uploader_key()] = Upload()  # same file again
    state.on_upload()
    results["deduplicated"] = len(state.library()) == 1
    st.session_state["pref_section_datasets"] = False  # a collapsed section
    state.reset_state()
    results["section_state_kept"] = st.session_state.get("pref_section_datasets") is False
    st.session_state["uploader_results"] = results


class TestUploadAndNotifications(unittest.TestCase):
    def test_upload_box_clears_and_dataset_stays(self):
        at = AppTest.from_function(_upload_script, kwargs={"data": CSV_B}, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        r = at.session_state["uploader_results"]
        self.assertTrue(r["cleared"])
        self.assertEqual((r["active"], r["in_library"]), ("b.csv", 1))
        self.assertTrue(r["deduplicated"])
        self.assertTrue(r["section_state_kept"])
        toasts = [t.value for t in at.toast]
        self.assertIn("Added b.csv", toasts)
        self.assertIn("Switched to b.csv", toasts)


class FlakyAgent:
    """Fails on the first call, then answers (simulates a temporary API error)."""

    calls = 0

    def ask(self, question, df, memory, dataset_name, ui_filtered_df=None):
        from agent import AgentReply

        FlakyAgent.calls += 1
        if FlakyAgent.calls == 1:
            return AgentReply("The AI service is busy. Please try again.", error=True)
        memory.add_turn(question, "ok")
        return AgentReply(f"Answer to: {question}")


class TestSidebarAndChat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.env = patch.dict(os.environ, {"LOCAL_CHAT_HISTORY": "on", "LOCAL_DATASET_STORAGE": "on",
                                           "CHAT_HISTORY_DB": str(Path(self.tmp) / "h.db"),
                                           "LOCAL_DATASET_DIR": str(Path(self.tmp) / "d")})
        self.env.start()
        FlakyAgent.calls = 0
        self.agent = patch("ui.assistant._get_agent", return_value=FlakyAgent())
        self.agent.start()
        self.at = AppTest.from_file(APP, default_timeout=60).run()
        self.at.button(key="sample_button").click().run()

    def tearDown(self):
        self.agent.stop()
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def assertNoErrors(self):
        self.assertEqual(len(self.at.exception), 0, [e.value for e in self.at.exception])

    def test_sections_are_collapsible(self):
        labels = [e.label for e in self.at.expander]
        for label in ("Workspace", "My datasets", "Recent chats", "Settings & privacy"):
            self.assertIn(label, labels)

    def test_context_bar_shows_active_dataset(self):
        bars = [m.value for m in self.at.markdown if 'class="context-bar"' in m.value]
        self.assertEqual(len(bars), 1)
        self.assertIn("sample_sales.csv", bars[0])
        self.assertIn("20 rows · 9 columns", bars[0])

    def test_retry_failed_answer(self):
        self.at.chat_input(key="chat_box").set_value("Total revenue?").run()
        messages = self.at.session_state["chat_messages"]
        self.assertTrue(messages[-1]["error"])
        self.at.button(key="retry_1").click().run()
        self.assertNoErrors()
        messages = self.at.session_state["chat_messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["content"], "Answer to: Total revenue?")
        self.assertFalse(messages[1].get("error"))

    def test_switching_datasets_in_the_sidebar(self):
        sample = self.at.session_state["uploader_active"]
        other = hashlib.sha256(CSV_B).hexdigest()
        library = self.at.session_state["uploader_library"]
        library[other] = {"id": other, "name": "b.csv", "kind": "csv", "data": CSV_B, "sheets": [],
                          "sheet": None, "size": len(CSV_B), "rows": None, "cols": None,
                          "saved": False, "added": time.time()}
        self.at.session_state["uploader_library"] = library
        self.at.run()
        self.at.chat_input(key="chat_box").set_value("hello").run()  # some chat on the sample

        self.at.button(key=f"ds_{other[:12]}").click().run()
        self.assertNoErrors()
        self.assertEqual(self.at.session_state["dataset_name"], "b.csv")
        self.assertEqual(self.at.session_state["chat_messages"], [])  # no context carried over
        for view in ("overview", "data", "quality", "statistics", "filter", "charts", "assistant"):
            self.at.button(key=f"nav_{view}").click().run()
            self.assertNoErrors()

        self.at.button(key=f"ds_{sample[:12]}").click().run()
        self.assertNoErrors()
        self.assertEqual(self.at.session_state["dataset_name"], "sample_sales.csv")
        metas = [m.value for m in self.at.markdown if "ds-meta active" in m.value]
        self.assertEqual(len(metas), 1)  # exactly one dataset is marked active
        self.assertIn("Active", metas[0])


def _rename_script(db: str):
    import streamlit as st

    from ui import history

    store = history.get_store()
    cid = store.create("first question", "a.csv", None, "fp")
    st.session_state[f"rename_{cid}"] = "Renamed chat"
    history.rename_conversation(cid)
    st.session_state["uploader_results"] = {"title": store.get(cid)["title"]}


class TestRenameNotification(unittest.TestCase):
    def test_rename_shows_confirmation(self):
        tmp = tempfile.mkdtemp()
        try:
            db = str(Path(tmp) / "h.db")
            with patch.dict(os.environ, {"LOCAL_CHAT_HISTORY": "on", "CHAT_HISTORY_DB": db}):
                at = AppTest.from_function(_rename_script, kwargs={"db": db}, default_timeout=60).run()
            self.assertEqual(at.session_state["uploader_results"]["title"], "Renamed chat")
            self.assertIn("Conversation renamed", [t.value for t in at.toast])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
