"""Regression tests for Phase 6: persistent chat history, dataset isolation, chart
downloads, deterministic titles, KPI labels, and report-file cautions."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from agent import ConversationMemory, DataAnalystAgent, ToolExecutor
from agent.labels import chart_title, measure_label
from agent.tool_registry import replay_tool_calls
from storage import ChatStore, make_title
from tools import create_chart
from ui.assistant import suggested_questions
from ui.downloads import chart_filename, png_export_html

from .test_agent_mocked import FakeClient, call, sales_df, text

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = str(Path(self.tmp) / "history.db")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

class TestChatStore(TempDirTestCase):
    def save_one(self, store):
        cid = store.create("Which region has the highest revenue?", "sales.csv", None, "fp1")
        store.add_messages(cid, [
            {"role": "user", "content": "Which region has the highest revenue?"},
            {"role": "assistant", "content": "South: 1,500", "language": "English",
             "tool_calls": [{"name": "calculate_metric", "arguments": {"aggregation": "count"},
                             "status": "ok"}],
             "artifacts": ["<figure object>"], "unverified": []},
        ], {"turns": [["q", "a"]], "last_analysis": {"tool": "x"}, "last_chart": None})
        return cid

    def test_survives_restart(self):
        cid = self.save_one(ChatStore(self.db))
        restarted = ChatStore(self.db)  # a new instance = app restart
        conversation = restarted.get(cid)
        self.assertEqual(conversation["title"], "Which region has the highest revenue")
        self.assertEqual([m["role"] for m in conversation["messages"]], ["user", "assistant"])
        self.assertEqual(conversation["messages"][1]["tool_calls"][0]["name"], "calculate_metric")
        self.assertEqual(conversation["memory"]["last_analysis"], {"tool": "x"})
        self.assertEqual(restarted.list()[0]["messages"], 2)

    def test_no_artifacts_or_data_are_stored(self):
        cid = self.save_one(ChatStore(self.db))
        message = ChatStore(self.db).get(cid)["messages"][1]
        self.assertNotIn("artifacts", message)
        raw = Path(self.db).read_bytes()
        self.assertNotIn(b"<figure object>", raw)

    def test_rename_and_delete(self):
        store = ChatStore(self.db)
        cid = self.save_one(store)
        store.rename(cid, "  Regional   revenue ")
        self.assertEqual(store.get(cid)["title"], "Regional revenue")
        with self.assertRaises(ValueError):
            store.rename(cid, "   ")
        store.delete(cid)
        self.assertIsNone(store.get(cid))
        self.assertEqual(store.list(), [])

    def test_titles(self):
        self.assertEqual(make_title("  what is   the total?  "), "what is the total")
        self.assertEqual(make_title(""), "New conversation")
        long = make_title("وريني total sales و total profit لكل region في bar chart مع تفاصيل كثيرة جدا")
        self.assertLessEqual(len(long), 61)
        self.assertTrue(long.endswith("…"))


# ---------------------------------------------------------------------------
# Conversation lifecycle and dataset isolation (inside a Streamlit session)
# ---------------------------------------------------------------------------

def _lifecycle_script():
    import streamlit as st

    from agent import ConversationMemory
    from ui import history
    from ui.state import set_dataset

    results = {}
    set_dataset(b"region,sales\nNorth,10\nSouth,20\n", "a.csv")
    memory = ConversationMemory()
    memory.ensure_dataset(st.session_state["dataset_id"])
    memory.add_turn("Total sales by region?", "South leads.")
    memory.record([{"tool": "group_and_aggregate",
                    "arguments": {"group_by": ["region"], "value_column": "sales",
                                  "aggregation": "sum",
                                  "filters": [{"column": "region", "operator": "==", "value": "North"}]}}])
    st.session_state["agent_memory"] = memory
    history.save_turn("Total sales by region?", {"role": "user", "content": "Total sales by region?"},
                      {"role": "assistant", "content": "South leads.", "tool_calls": []}, memory)
    cid = st.session_state["conversation_id"]
    results["saved"] = cid is not None

    history.new_chat()
    results["new_chat_empty"] = (st.session_state["chat_messages"] == []
                                 and "conversation_id" not in st.session_state
                                 and memory.last_analysis is None)

    history.open_conversation(cid)
    results["restored_live"] = (st.session_state.get("conversation_id") == cid
                                and len(st.session_state["chat_messages"]) == 2)
    results["restored_context"] = st.session_state["agent_memory"].last_analysis["tool"]

    # An unrelated dataset: nothing from the old conversation may remain active.
    set_dataset(b"product,units\nA,1\nB,2\n", "b.csv")
    results["switch_clears"] = all(k not in st.session_state
                                   for k in ("conversation_id", "chat_messages", "agent_memory"))

    # Opening the old conversation now is read-only (fingerprints differ).
    history.open_conversation(cid)
    results["read_only"] = (st.session_state.get(history.VIEW_KEY) == cid
                            and "conversation_id" not in st.session_state
                            and st.session_state.get("agent_memory") is None
                            or st.session_state["agent_memory"].last_analysis is None)

    # Same content under another file name matches (fingerprint ignores the name).
    set_dataset(b"region,sales\nNorth,10\nSouth,20\n", "renamed.csv")
    history.resume_waiting_conversation()
    results["resumed"] = st.session_state.get("conversation_id") == cid

    # Edited content does not match.
    history.new_chat()
    set_dataset(b"region,sales\nNorth,11\nSouth,20\n", "a.csv")
    history.open_conversation(cid)
    results["edited_is_read_only"] = "conversation_id" not in st.session_state

    history.clear_chat()  # clearing while viewing read-only leaves the saved copy
    results["still_saved"] = history.get_store().get(cid) is not None
    history.delete_conversation(cid)
    results["deleted"] = history.get_store().get(cid) is None
    st.session_state["uploader_results"] = results


def _disabled_script():
    import streamlit as st

    from agent import ConversationMemory
    from ui import history
    from ui.state import set_dataset

    set_dataset(b"region,sales\nNorth,10\n", "a.csv")
    st.session_state[history.SAVE_KEY] = False
    history.save_turn("q", {"role": "user", "content": "q"},
                      {"role": "assistant", "content": "a"}, ConversationMemory())
    st.session_state["uploader_results"] = {
        "saved": "conversation_id" in st.session_state,
        "store_exists": history.get_store() is not None,
    }


class TestConversationLifecycle(TempDirTestCase):
    def run_script(self, script, mode="on"):
        with patch.dict(os.environ, {"LOCAL_CHAT_HISTORY": mode, "CHAT_HISTORY_DB": self.db}):
            at = AppTest.from_function(script, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        return at.session_state["uploader_results"]

    def test_lifecycle_and_dataset_isolation(self):
        results = self.run_script(_lifecycle_script)
        for key in ("saved", "new_chat_empty", "restored_live", "switch_clears", "read_only",
                    "resumed", "edited_is_read_only", "still_saved", "deleted"):
            self.assertTrue(results[key], key)
        self.assertEqual(results["restored_context"], "group_and_aggregate")

    def test_saving_can_be_disabled(self):
        results = self.run_script(_disabled_script)
        self.assertFalse(results["saved"])
        self.assertTrue(results["store_exists"])
        self.assertEqual(ChatStore(self.db).list(), [])
        results = self.run_script(_disabled_script, mode="off")
        self.assertFalse(results["store_exists"])

    def test_auto_mode_is_off_without_localhost(self):
        results = self.run_script(_disabled_script, mode="auto")
        self.assertFalse(results["store_exists"])  # AppTest has no localhost Host header


# ---------------------------------------------------------------------------
# Full app: chat saved, restored after restart, charts recalculated, downloads, KPIs
# ---------------------------------------------------------------------------

class FakeAgent:
    """Returns two KPI cards and a chart, with the tool calls that produced them."""

    def ask(self, question, df, memory, dataset_name, ui_filtered_df=None):
        from agent import AgentReply

        calls = [
            {"name": "calculate_metric", "arguments": {"aggregation": "sum", "value_column": "revenue"},
             "status": "ok"},
            {"name": "calculate_metric", "arguments": {"aggregation": "mean", "value_column": "revenue"},
             "status": "ok"},
            {"name": "create_chart", "arguments": {"chart_type": "bar", "x": "region",
                                                   "y": ["revenue", "units"]}, "status": "ok"},
        ]
        artifacts = replay_tool_calls(df, calls)
        memory.add_turn(question, "answer")
        return AgentReply(f"Answer to: {question}", artifacts, tool_calls=calls)


class TestAppHistory(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.env = patch.dict(os.environ, {"LOCAL_CHAT_HISTORY": "on", "CHAT_HISTORY_DB": self.db})
        self.env.start()
        self.agent = patch("ui.assistant._get_agent", return_value=FakeAgent())
        self.agent.start()

    def tearDown(self):
        self.agent.stop()
        self.env.stop()
        super().tearDown()

    def start_app(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        next(b for b in at.button if b.key == "sample_button").click().run()
        return at

    def test_chat_is_saved_and_restored_after_restart(self):
        at = self.start_app()
        at.chat_input(key="chat_box").set_value("Revenue overview").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

        # KPI cards with readable labels, side by side in one row container.
        labels = [m.label for m in at.metric]
        self.assertIn("Total revenue", labels)
        self.assertIn("Average revenue", labels)
        # Chart download options.
        self.assertIn("Interactive HTML", [d.label for d in at.get("download_button")])

        saved = ChatStore(self.db).list()
        self.assertEqual([c["title"] for c in saved], ["Revenue overview"])

        # "Restart": a brand new session on the same database.
        at = self.start_app()
        self.assertEqual(at.session_state["chat_messages"], [])
        next(b for b in at.button if b.key == f"conv_{saved[0]['id']}").click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        messages = at.session_state["chat_messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        kinds = [a.kind for a in messages[1]["artifacts"]]  # recalculated from tool calls
        self.assertEqual(kinds, ["metric", "metric", "chart"])
        self.assertEqual([t.name for t in messages[1]["artifacts"][2].data.data], ["revenue", "units"])

    def test_clear_chat_deletes_saved_conversation(self):
        at = self.start_app()
        at.chat_input(key="chat_box").set_value("Revenue overview").run()
        self.assertEqual(len(ChatStore(self.db).list()), 1)
        next(b for b in at.button if b.key == "clear_chat").click().run()
        self.assertEqual(ChatStore(self.db).list(), [])
        self.assertEqual(at.session_state["chat_messages"], [])

    def test_saved_chat_reconnects_or_is_read_only(self):
        at = self.start_app()
        at.chat_input(key="chat_box").set_value("Revenue overview").run()
        cid = ChatStore(self.db).list()[0]["id"]
        digest = at.session_state["uploader_active"]

        # Closed but still in My Datasets: opening the chat reconnects automatically.
        next(b for b in at.button if b.key == "clear_dataset").click().run()
        self.assertNotIn("df", at.session_state)
        next(b for b in at.button if b.key == f"conv_{cid}").click().run()
        self.assertEqual(at.session_state["conversation_id"], cid)
        self.assertEqual(at.session_state["uploader_active"], digest)

        # Removed from My Datasets: the chat opens read-only with a reconnect upload.
        next(b for b in at.button if b.key == f"remove_{digest[:12]}").click().run()
        next(b for b in at.button if b.key == f"conv_{cid}").click().run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        notice = " ".join(i.value for i in at.info)
        self.assertIn("Dataset needed to continue", notice)
        self.assertIn("sample_sales.csv", notice)  # the required file name is shown
        self.assertTrue(at.chat_input(key="chat_box_readonly").disabled)


# ---------------------------------------------------------------------------
# Titles, labels, downloads, suggestions, cautions
# ---------------------------------------------------------------------------

class TestDeterministicTitles(unittest.TestCase):
    def setUp(self):
        self.df = sales_df()

    def test_model_title_is_ignored(self):
        result = ToolExecutor(self.df).execute("create_chart", {
            "chart_type": "bar", "x": "region", "y": "revenue",
            "title": "Total revenue and profit by region"}).result
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["title"], "Total revenue by region")

    def test_titles_match_plotted_measures(self):
        ex = ToolExecutor(self.df)
        self.assertEqual(ex.execute("create_chart", {"chart_type": "bar", "x": "region",
                                                     "y": ["revenue", "units"]}).result["title"],
                         "Total revenue and Total units by region")
        result = ex.execute("create_chart", {
            "chart_type": "line", "x": "date", "y": ["revenue", "units"],
            "aggregation": ["sum", "mean"], "date_frequency": "month",
            "filters": [{"column": "region", "operator": "==", "value": "North"}]}).result
        self.assertEqual(result["title"], "Total revenue and Average units per month · region = North")
        self.assertEqual(ex.execute("create_chart", {"chart_type": "bar", "x": "product"})
                         .result["title"], "Number of rows by product")

    def test_arabic_titles_keep_column_names(self):
        ex = ToolExecutor(self.df, language="Arabic")
        title = ex.execute("create_chart", {"chart_type": "bar", "x": "region",
                                            "y": ["revenue", "units"]}).result["title"]
        self.assertEqual(title, "إجمالي revenue وإجمالي units حسب region")
        self.assertEqual(chart_title("histogram", "revenue", None, [], "Arabic"), "توزيع revenue")

    def test_kpi_labels_are_readable(self):
        self.assertEqual(measure_label("Sales", "sum"), "Total Sales")
        self.assertEqual(measure_label("Sales", "mean", "Arabic"), "متوسط Sales")
        outcome = ToolExecutor(self.df).execute("calculate_metric", {
            "aggregation": "sum", "value_column": "revenue",
            "filters": [{"column": "region", "operator": "in", "value": ["North", "South"]}]})
        self.assertEqual(outcome.artifacts[0].title, "Total revenue · region ∈ North, South")


class TestChartDownloads(unittest.TestCase):
    def test_filenames(self):
        self.assertEqual(chart_filename("Total Sales and Total Profit by Region · Region = West"),
                         "total-sales-and-total-profit-by-region-region-west")
        self.assertEqual(chart_filename("إجمالي Sales حسب Region"), "إجمالي-sales-حسب-region")
        self.assertEqual(chart_filename(None), "chart")
        self.assertEqual(chart_filename("<b></b> !!"), "chart")

    def test_png_export_uses_the_displayed_figure(self):
        fig = create_chart(sales_df(), "bar", "region", ["revenue", "units"],
                           title="Revenue </script><script>alert(1)</script>")
        page = png_export_html(fig, "revenue")
        self.assertIn("Plotly.downloadImage", page)
        self.assertIn('"revenue"', page)
        # Text from the data cannot close the script block or inject markup.
        self.assertNotIn("<script>alert(1)", page)
        self.assertIn(r"</script>", page)
        self.assertEqual(page.count("</script>"), 2)  # only the app's own script tags
        self.assertIn('format: "png"', page)


class TestSuggestionsAndCaution(unittest.TestCase):
    def test_unsuitable_columns_are_not_suggested(self):
        df = pd.DataFrame({
            "order_id": range(20), "constant": ["x"] * 20,
            "region": ["N", "S"] * 10, "sales": [float(i) for i in range(20)],
        })
        joined = " ".join(suggested_questions(df))
        self.assertNotIn("order_id", joined)
        self.assertNotIn("constant", joined)
        self.assertIn("sales", joined)

    def test_report_files_are_flagged_in_answers(self):
        report = pd.DataFrame({"Sales Report": ["Region", "North", "Total"],
                               "Unnamed: 1": ["Sales", 10, 10], "Unnamed: 2": [None] * 3})
        client = FakeClient(text("This looks like a report."))
        reply = DataAnalystAgent(client, retry_delay=0).ask("Total sales?", report, ConversationMemory())
        self.assertTrue(reply.data_caution)
        reply = DataAnalystAgent(FakeClient(text("ok")), retry_delay=0).ask(
            "rows?", sales_df(), ConversationMemory())
        self.assertFalse(reply.data_caution)


class TestFollowUpsWithMeasures(unittest.TestCase):
    def test_independent_question_drops_previous_grouping_and_filters(self):
        df, memory = sales_df(), ConversationMemory()
        memory.ensure_dataset("d")
        agent = DataAnalystAgent(FakeClient(
            call("group_and_aggregate", group_by=["region"],
                 measures=[{"column": "revenue", "aggregation": "sum"},
                           {"column": "units", "aggregation": "sum"}],
                 filters=[{"column": "product", "operator": "==", "value": "A"}]),
            text("Done.")), retry_delay=0)
        agent.ask("revenue and units by region for product A", df, memory)
        agent = DataAnalystAgent(FakeClient(call("calculate_metric", aggregation="count"),
                                            text("8 rows.")), retry_delay=0)
        reply = agent.ask("How many orders are there?", df, memory)
        self.assertEqual(reply.artifacts[0].data["value"], 8)  # full data, no old filter
        self.assertEqual(memory.last_analysis, {"tool": "calculate_metric",
                                                "arguments": {"aggregation": "count"}})


if __name__ == "__main__":
    unittest.main()
