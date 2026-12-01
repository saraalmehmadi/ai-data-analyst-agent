"""Smoke tests for the Streamlit app using Streamlit's built-in AppTest runner."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def by_key(at: AppTest, key: str):
    return next(b for b in at.button if b.key == key)


VIEWS = ["assistant", "overview", "data", "quality", "statistics", "filter", "charts"]


class TestAppSmoke(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(APP, default_timeout=60).run()

    def assertNoErrors(self):
        self.assertEqual(len(self.at.exception), 0, [e.value for e in self.at.exception])
        self.assertEqual(len(self.at.error), 0, [e.value for e in self.at.error])

    def load_sample(self):
        by_key(self.at, "sample_button").click().run()
        self.assertNoErrors()

    def goto(self, view):
        by_key(self.at, f"nav_{view}").click().run()
        self.assertNoErrors()

    def test_home_screen_without_data(self):
        self.assertNoErrors()
        self.assertIn("Open the sample dataset", [b.label for b in self.at.button])
        self.assertFalse([b for b in self.at.button if str(b.key).startswith("nav_")])

    def test_assistant_is_default_and_every_view_renders(self):
        self.load_sample()
        self.assertEqual(self.at.session_state["view"], "assistant")
        self.assertEqual(len(self.at.chat_input), 1)
        for view in VIEWS:
            with self.subTest(view=view):
                self.goto(view)
                self.assertEqual(self.at.session_state["view"], view)
        self.goto("overview")
        metrics = {m.label: m.value for m in self.at.metric}
        self.assertEqual(metrics["Rows"], "20")
        self.assertEqual(metrics["Columns"], "9")
        self.assertEqual(metrics["Missing cells"], "2")

    def test_statistics_exclude_identifier_columns(self):
        self.load_sample()
        self.goto("statistics")
        stats = self.at.dataframe[0].value
        self.assertNotIn("order_id", stats.index)
        self.assertIn("revenue", stats.index)
        self.assertEqual(stats.loc["revenue", "sum"], "17,895")  # whole numbers without .0
        self.assertEqual(stats.loc["customer_rating", "sum"], "75.9")

    def test_filter_and_chart_on_filtered_data(self):
        self.load_sample()
        self.goto("filter")
        self.at.selectbox(key="f_col_0").set_value("region").run()
        self.at.selectbox(key="f_val_0_region_==").set_value("North").run()
        button(self.at, "Apply").click().run()
        self.assertNoErrors()
        self.assertEqual(len(self.at.session_state["filtered_df"]), 5)

        self.goto("charts")
        self.at.radio(key="chart_source").set_value("Filtered data").run()
        self.at.selectbox(key="chart_x_bar").set_value("product").run()
        self.assertNoErrors()

    def test_chart_types_render(self):
        self.load_sample()
        self.goto("charts")
        for chart_type in ["bar", "line", "scatter", "histogram", "box", "pie"]:
            with self.subTest(chart_type=chart_type):
                self.at.session_state["chart_type"] = chart_type
                self.at.run()
                self.assertNoErrors()

    def test_clear_dataset_resets_state(self):
        self.load_sample()
        self.at.session_state["filter_ids"] = [0, 1, 2]
        by_key(self.at, "clear_dataset").click().run()
        self.assertNoErrors()
        self.assertNotIn("df", self.at.session_state)
        self.assertNotIn("filter_ids", self.at.session_state)
        self.assertNotIn("view", self.at.session_state)


class FakeAgent:
    """Stands in for Gemini in UI tests (no network)."""

    def ask(self, question, df, memory, dataset_name, ui_filtered_df=None):
        from agent import AgentReply, Artifact
        from tools import create_chart

        memory.add_turn(question, "answer")
        fig = create_chart(df, "bar", "region", "revenue")
        return AgentReply(f"Answer to: {question}", [Artifact("chart", "Revenue", fig)])


class TestAssistantChat(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("ui.assistant._get_agent", return_value=FakeAgent())
        self.patcher.start()
        self.at = AppTest.from_file(APP, default_timeout=60).run()
        by_key(self.at, "sample_button").click().run()

    def tearDown(self):
        self.patcher.stop()

    def test_suggested_question_gets_answer_with_chart(self):
        suggestion = next(b for b in self.at.button if b.key == "suggest_0")
        suggestion.click().run()
        self.assertEqual(len(self.at.exception), 0, [e.value for e in self.at.exception])
        messages = self.at.session_state["chat_messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["content"], f"Answer to: {suggestion.label}")
        self.assertEqual(messages[1]["artifacts"][0].kind, "chart")

    def test_clear_chat_and_dataset_change_reset_conversation(self):
        self.at.chat_input(key="chat_box").set_value("How many rows?").run()
        self.assertEqual(len(self.at.session_state["chat_messages"]), 2)
        by_key(self.at, "clear_chat").click().run()
        self.assertEqual(self.at.session_state["chat_messages"], [])
        self.assertEqual(self.at.session_state["agent_memory"].turns, [])

        self.at.chat_input(key="chat_box").set_value("How many rows?").run()
        by_key(self.at, "clear_dataset").click().run()
        self.assertNotIn("chat_messages", self.at.session_state)
        self.assertNotIn("agent_memory", self.at.session_state)

    def test_suggestions_use_dataset_columns(self):
        labels = [b.label for b in self.at.button if str(b.key).startswith("suggest_")]
        self.assertIn("Which region has the highest total units?", labels)
        self.assertTrue(any("وش" in label for label in labels))


def _upload_script():
    # Runs inside AppTest: simulates two uploads, then a broken file.
    import streamlit as st

    from ui.state import set_dataset

    set_dataset(b"city,sales\nOslo,10\nRome,20\n", "first.csv")
    st.session_state["chart_title"] = "old dataset setting"
    set_dataset(b"product,units\nA,1\nB,2\nC,3\n", "second.csv")
    set_dataset(b"a, a\n1,2\n", "broken.csv")


class TestUploadState(unittest.TestCase):
    def test_new_upload_resets_state_and_bad_file_keeps_current_data(self):
        at = AppTest.from_function(_upload_script, default_timeout=60).run()
        self.assertEqual(len(at.exception), 0)
        state = at.session_state
        self.assertEqual(state["dataset_name"], "second.csv")
        self.assertEqual(len(state["df"]), 3)
        self.assertNotIn("chart_title", state)
        self.assertIn("duplicate column names", state["load_error"])


def _excel_bytes() -> bytes:
    import io

    import pandas as pd

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"region": ["North", "South"], "sales": [10, 20]}).to_excel(
            writer, sheet_name="Sales", index=False)
        pd.DataFrame({"item": ["Rent", "Power", "Staff"], "cost": [5, 6, 7]}).to_excel(
            writer, sheet_name="Costs", index=False)
    return buffer.getvalue()


def _worksheet_script(data: bytes):
    # Runs inside AppTest: upload an Excel file, chat, then switch worksheet.
    import streamlit as st

    from agent import ConversationMemory
    from ui.state import SHEET_KEY, active_entry, on_sheet_change, on_upload, uploader_key

    class Upload:
        name = "book.xlsx"

        def getvalue(self):
            return data

    st.session_state[uploader_key()] = Upload()
    on_upload()
    st.session_state["after_upload"] = (st.session_state["dataset_sheet"],
                                        list(active_entry()["sheets"]))
    memory = ConversationMemory()
    memory.ensure_dataset(st.session_state["dataset_id"])
    memory.add_turn("q", "a")
    st.session_state.update(chat_messages=[{"role": "user"}], agent_memory=memory,
                            filtered_df="old", view="charts")
    st.session_state[SHEET_KEY] = "Costs"
    on_sheet_change()


class TestExcelWorksheets(unittest.TestCase):
    def test_upload_detects_sheets_and_switching_resets_session(self):
        at = AppTest.from_function(_worksheet_script, kwargs={"data": _excel_bytes()},
                                   default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        state = at.session_state
        self.assertEqual(state["dataset_sheet"], "Costs")
        self.assertEqual(list(state["df"].columns), ["item", "cost"])
        for key in ("chat_messages", "agent_memory", "filtered_df", "view", "after_upload"):
            self.assertNotIn(key, state)   # everything from the old sheet is gone
        entry = next(iter(state["uploader_library"].values()))
        self.assertEqual(entry["sheets"], ["Sales", "Costs"])
        self.assertEqual(entry["sheet"], "Costs")  # the workbook remembers its worksheet


if __name__ == "__main__":
    unittest.main()
