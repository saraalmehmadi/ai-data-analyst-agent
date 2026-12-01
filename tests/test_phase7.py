"""Regression tests for Phase 7: dataset library, optional local dataset storage,
automatic conversation reconnection, worksheet isolation, storage restrictions,
chart cautions, short mixed-language requests, and Git exclusions."""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from agent import ToolExecutor
from agent.grounding import reply_language
from storage import DatasetStore

from .test_agent_mocked import sales_df

ROOT = Path(__file__).resolve().parent.parent
CSV_A = b"region,sales\nNorth,10\nSouth,20\n"
CSV_B = b"product,units\nA,1\nB,2\nC,3\n"


def workbook() -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"region": ["North", "South"], "sales": [10, 20]}).to_excel(
            writer, sheet_name="Sales", index=False)
        pd.DataFrame({"item": ["Rent", "Power"], "cost": [5, 6]}).to_excel(
            writer, sheet_name="Costs", index=False)
    return buffer.getvalue()


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_script(self, script, env=None, **kwargs):
        variables = {"CHAT_HISTORY_DB": str(self.tmp / "history.db"),
                     "LOCAL_DATASET_DIR": str(self.tmp / "datasets"),
                     "LOCAL_CHAT_HISTORY": "on", "LOCAL_DATASET_STORAGE": "on", **(env or {})}
        with patch.dict(os.environ, variables):
            at = AppTest.from_function(script, kwargs=kwargs, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        return at.session_state["uploader_results"]


# ---------------------------------------------------------------------------
# DatasetStore
# ---------------------------------------------------------------------------

class TestDatasetStore(TempDirTestCase):
    def test_save_list_load_delete_clear(self):
        store = DatasetStore(self.tmp)
        digest = store.save(CSV_A, "../../evil name.csv", "csv")
        self.assertTrue((self.tmp / f"{digest}.csv").exists())   # stored by hash, not by name
        self.assertFalse((self.tmp.parent / "evil name.csv").exists())
        self.assertEqual(DatasetStore(self.tmp).load(digest), CSV_A)  # survives a restart
        self.assertEqual(store.list()[0]["name"], "../../evil name.csv")
        store.save(CSV_B, "b.csv", "csv")
        store.delete(digest)
        self.assertEqual([e["name"] for e in store.list()], ["b.csv"])
        store.clear()
        self.assertEqual(store.list(), [])
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["index.json"])

    def test_nothing_is_written_until_a_dataset_is_saved(self):
        folder = self.tmp / "not-yet"
        store = DatasetStore(folder)
        self.assertEqual(store.list(), [])
        self.assertFalse(folder.exists())  # opening the store creates nothing on disk
        store.clear()                      # safe on an empty store
        store.save(CSV_A, "a.csv", "csv")
        self.assertTrue(folder.exists())

    def test_changed_file_is_rejected(self):
        store = DatasetStore(self.tmp)
        digest = store.save(CSV_A, "a.csv", "csv")
        (self.tmp / f"{digest}.csv").write_bytes(CSV_A + b"West,99\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            store.load(digest)

    def test_invalid_identifiers_are_rejected(self):
        store = DatasetStore(self.tmp)
        with self.assertRaises(ValueError):
            store._path("../index", "csv")
        with self.assertRaises(ValueError):
            store._path("a" * 64, "exe")


# ---------------------------------------------------------------------------
# Library behaviour inside a Streamlit session
# ---------------------------------------------------------------------------

def _switching_script(csv_a: bytes, csv_b: bytes, book: bytes):
    import streamlit as st

    from ui import state

    r = {}
    a = state.add_to_library(csv_a, "a.csv")
    b = state.add_to_library(book, "book.xlsx")
    state.add_to_library(csv_a, "a-copy.csv")  # same content: no duplicate
    r["library_size"] = len(state.library())

    state.activate(a["id"])
    st.session_state.update(chat_messages=["old"], filtered_df="old", view="charts")
    state.activate(b["id"])
    r["switch_resets"] = all(k not in st.session_state for k in ("chat_messages", "filtered_df", "view"))
    r["first_sheet"] = st.session_state["dataset_sheet"]

    st.session_state[state.SHEET_KEY] = "Costs"
    state.on_sheet_change()
    state.activate(a["id"])
    state.activate(b["id"])
    r["sheet_remembered"] = st.session_state["dataset_sheet"]
    r["columns"] = list(state.get_df().columns)

    state.remove_dataset(b["id"])
    r["removed_active"] = state.get_df() is None and b["id"] not in state.library()

    for i in range(state.MAX_LIBRARY_FILES + 3):
        state.add_to_library(f"n\n{i}\n".encode(), f"f{i}.csv")
    r["limited"] = len(state.library()) <= state.MAX_LIBRARY_FILES
    st.session_state["uploader_results"] = r


def _reconnect_script(csv_a: bytes, book: bytes):
    import streamlit as st

    from agent import ConversationMemory
    from ui import history, state

    r = {}

    def chat(question):
        memory = ConversationMemory()
        memory.ensure_dataset(st.session_state["dataset_id"])
        memory.add_turn(question, "answer")
        memory.record([{"tool": "calculate_metric", "arguments": {"aggregation": "count"}}])
        st.session_state["agent_memory"] = memory
        history.save_turn(question, {"role": "user", "content": question},
                          {"role": "assistant", "content": "answer", "tool_calls": []}, memory)
        return st.session_state["conversation_id"]

    a = state.add_to_library(csv_a, "a.csv")
    b = state.add_to_library(book, "book.xlsx")
    state.activate(a["id"])
    chat_a = chat("question about a")
    state.activate(b["id"], "Sales")
    chat_sales = chat("question about the Sales sheet")
    state.activate(b["id"], "Costs")
    r["sheet_switch_clears"] = "conversation_id" not in st.session_state

    history.open_conversation(chat_a)          # dataset A is in the library: reconnect
    r["reconnected_a"] = (st.session_state.get("conversation_id") == chat_a
                          and st.session_state["dataset_name"] == "a.csv")
    r["memory_is_for_a"] = st.session_state["agent_memory"].dataset_id == st.session_state["dataset_id"]

    history.open_conversation(chat_sales)      # same workbook, other sheet: switch sheet back
    r["reconnected_sheet"] = (st.session_state.get("conversation_id") == chat_sales
                              and st.session_state["dataset_sheet"] == "Sales")

    state.remove_dataset(a["id"])
    history.open_conversation(chat_a)          # no longer available: read-only
    r["read_only"] = (st.session_state.get(history.VIEW_KEY) == chat_a
                      and "conversation_id" not in st.session_state)
    st.session_state["uploader_results"] = r


def _persist_script(csv_a: bytes, enable: bool):
    import streamlit as st

    from ui import state

    state.init_library()
    st.session_state[state.SAVE_DATASETS_KEY] = enable
    entry = state.add_to_library(csv_a, "a.csv")
    store = state.dataset_store()
    st.session_state["uploader_results"] = {
        "store": store is not None,
        "saved": bool(entry and entry["saved"]),
        "on_disk": [e["name"] for e in store.list()] if store else [],
    }


def _restart_script():
    import streamlit as st

    from ui import state

    state.init_library()  # a new session = app restart
    entries = list(state.library().values())
    r = {"listed": [(e["name"], e["data"] is None, e["saved"]) for e in entries]}
    r["activated"] = bool(entries) and state.activate(entries[0]["id"])
    r["rows"] = len(state.get_df()) if state.get_df() is not None else None
    state.delete_all_saved_datasets()
    r["after_clear"] = [e["name"] for e in state.dataset_store().list()]
    r["save_off"] = st.session_state[state.SAVE_DATASETS_KEY] is False
    st.session_state["uploader_results"] = r


def _tampered_script():
    import streamlit as st

    from ui import state

    state.init_library()
    entry = next(iter(state.library().values()))
    ok = state.activate(entry["id"])
    st.session_state["uploader_results"] = {"activated": ok, "df": state.get_df() is not None,
                                            "error": st.session_state.get("load_error", "")}


def _availability_script():
    import streamlit as st

    from ui import history, state

    st.session_state["uploader_results"] = {"datasets": state.dataset_store() is not None,
                                            "history": history.get_store() is not None}


class TestDatasetLibrary(TempDirTestCase):
    def test_switching_worksheets_removal_and_limits(self):
        r = self.run_script(_switching_script, csv_a=CSV_A, csv_b=CSV_B, book=workbook())
        self.assertEqual(r["library_size"], 2)
        self.assertTrue(r["switch_resets"])
        self.assertEqual(r["first_sheet"], "Sales")
        self.assertEqual(r["sheet_remembered"], "Costs")
        self.assertEqual(r["columns"], ["item", "cost"])
        self.assertTrue(r["removed_active"])
        self.assertTrue(r["limited"])

    def test_conversations_reconnect_without_reupload(self):
        r = self.run_script(_reconnect_script, csv_a=CSV_A, book=workbook())
        for key in ("sheet_switch_clears", "reconnected_a", "memory_is_for_a",
                    "reconnected_sheet", "read_only"):
            self.assertTrue(r[key], key)


class TestLocalDatasetStorage(TempDirTestCase):
    def test_off_by_default(self):
        r = self.run_script(_persist_script, csv_a=CSV_A, enable=False)
        self.assertTrue(r["store"])
        self.assertFalse(r["saved"])
        self.assertEqual(r["on_disk"], [])

    def test_saved_datasets_survive_restart_and_can_be_cleared(self):
        r = self.run_script(_persist_script, csv_a=CSV_A, enable=True)
        self.assertEqual((r["saved"], r["on_disk"]), (True, ["a.csv"]))
        r = self.run_script(_restart_script)
        self.assertEqual(r["listed"], [("a.csv", True, True)])  # listed, bytes loaded on demand
        self.assertTrue(r["activated"])
        self.assertEqual(r["rows"], 2)
        self.assertEqual(r["after_clear"], [])
        self.assertTrue(r["save_off"])

    def test_changed_saved_file_is_not_reconnected(self):
        self.run_script(_persist_script, csv_a=CSV_A, enable=True)
        saved = next((self.tmp / "datasets").glob("*.csv"))
        saved.write_bytes(CSV_A + b"West,1\n")
        r = self.run_script(_tampered_script)
        self.assertFalse(r["activated"])
        self.assertFalse(r["df"])
        self.assertIn("changed", r["error"])

    def test_shared_deployments_disable_local_storage(self):
        r = self.run_script(_availability_script,
                            env={"LOCAL_CHAT_HISTORY": "auto", "LOCAL_DATASET_STORAGE": "auto"})
        self.assertEqual(r, {"datasets": False, "history": False})  # no localhost Host header
        r = self.run_script(_availability_script,
                            env={"LOCAL_CHAT_HISTORY": "off", "LOCAL_DATASET_STORAGE": "off"})
        self.assertEqual(r, {"datasets": False, "history": False})


class TestSidebarApp(TempDirTestCase):
    def test_my_datasets_and_settings_render(self):
        env = {"CHAT_HISTORY_DB": str(self.tmp / "h.db"), "LOCAL_DATASET_DIR": str(self.tmp / "d"),
               "LOCAL_CHAT_HISTORY": "on", "LOCAL_DATASET_STORAGE": "on"}
        with patch.dict(os.environ, env):
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
            self.assertTrue(at.button(key="new_chat").disabled)  # no dataset yet
            at.button(key="sample_button").click().run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            digest = at.session_state["uploader_active"]
            self.assertEqual(at.button(key=f"ds_{digest[:12]}").label, "sample_sales.csv")
            self.assertFalse(at.button(key="new_chat").disabled)
            toggles = {t.label: t.value for t in at.toggle}
            self.assertEqual(toggles["Save datasets on this computer"], False)  # off by default
            self.assertEqual(toggles["Save chats on this computer"], True)


# ---------------------------------------------------------------------------
# Conversation experience
# ---------------------------------------------------------------------------

class TestChartCautionsAndLanguage(unittest.TestCase):
    def test_line_over_unordered_categories_gets_caution(self):
        outcome = ToolExecutor(sales_df()).execute(
            "create_chart", {"chart_type": "line", "x": "region", "y": "revenue"})
        self.assertIn("no natural order", outcome.result["caution"])
        self.assertEqual(outcome.artifacts[0].note, outcome.result["caution"])
        arabic = ToolExecutor(sales_df(), language="Arabic").execute(
            "create_chart", {"chart_type": "line", "x": "region", "y": "revenue"})
        self.assertIn("ترتيب طبيعي", arabic.result["caution"])

    def test_ordered_axes_have_no_caution(self):
        ex = ToolExecutor(sales_df())
        for args in ({"chart_type": "line", "x": "date", "y": "revenue"},
                     {"chart_type": "bar", "x": "region", "y": "revenue"},
                     {"chart_type": "line", "x": "date", "y": "revenue", "date_frequency": "month"}):
            with self.subTest(**args):
                self.assertNotIn("caution", ex.execute("create_chart", args).result)

    def test_short_mixed_requests(self):
        for question in ["خليها line chart", "حولها pie chart", "سوها bar", "الإيرادات by category"]:
            with self.subTest(question=question):
                self.assertEqual(reply_language(question), "Arabic")
        for question in ["make it a line chart", "show me المبيعات by region"]:
            with self.subTest(question=question):
                self.assertEqual(reply_language(question), "English")


# ---------------------------------------------------------------------------
# Git exclusions
# ---------------------------------------------------------------------------

class TestGitIgnore(TempDirTestCase):
    def test_private_files_are_ignored(self):
        if shutil.which("git") is None:
            self.skipTest("git is not installed")
        shutil.copy(ROOT / ".gitignore", self.tmp / ".gitignore")
        subprocess.run(["git", "init", "-q"], cwd=self.tmp, check=True)
        private = [".env", ".local_datasets/abc.csv", ".local_datasets/index.json",
                   ".chat_history/history.db", "data/superstore.xlsx", "data/private.csv",
                   "notes.sqlite3", "app.log"]
        public = ["app.py", "data/sample_sales.csv", ".env.example", "tests/test_phase7.py"]
        for name in private + public:
            path = self.tmp / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x")
        result = subprocess.run(["git", "check-ignore", *private, *public], cwd=self.tmp,
                                capture_output=True, text=True)
        ignored = set(result.stdout.split())
        self.assertEqual(ignored, set(private))


if __name__ == "__main__":
    unittest.main()
