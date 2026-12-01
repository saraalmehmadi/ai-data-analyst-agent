"""LIVE Gemini tests: real API calls with the sample dataset.

Skipped by default. They need GEMINI_API_KEY (from .env) and use API quota.
Run them with:

    set RUN_LIVE_TESTS=1            (Windows cmd)     $env:RUN_LIVE_TESTS="1"  (PowerShell)
    python -m unittest tests.test_agent_live -v

Expected numbers are computed with the tested tools, never hardcoded from the model.
Model answers can vary in wording, so assertions check tool calls and key numbers.
"""

import os
import time
import unittest
from pathlib import Path

from dotenv import load_dotenv

from agent import ConversationMemory, DataAnalystAgent, create_client, is_arabic
from tools import compute_metric, filter_data, load_csv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
LIVE = os.environ.get("RUN_LIVE_TESTS") == "1" and bool(os.environ.get("GEMINI_API_KEY"))


def digits(text: str) -> str:
    """'7,600' and '٧٬٦٠٠' -> '7600' so numbers can be found in any formatting."""
    arabic_digits = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    return "".join(c for c in text.translate(arabic_digits) if c.isdigit() or c in " .\n")


@unittest.skipUnless(LIVE, "Live Gemini tests: set RUN_LIVE_TESTS=1 and GEMINI_API_KEY to run.")
class TestGeminiLive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_csv(ROOT / "data" / "sample_sales.csv")
        cls.agent = DataAnalystAgent(create_client(), retry_delay=8)

    def setUp(self):
        time.sleep(3)  # stay below free-tier rate limits
        self.memory = ConversationMemory()
        self.memory.ensure_dataset("sample")

    def ask(self, question):
        reply = self.agent.ask(question, self.df, self.memory, "sample_sales.csv")
        self.assertFalse(reply.error, reply.text)
        return reply

    def region_total(self, region):
        rows = filter_data(self.df, {"column": "region", "operator": "==", "value": region})
        return compute_metric(rows, "revenue", "sum")["value"]

    def test_english_grouped_question(self):
        reply = self.ask("Which region has the highest total revenue?")
        self.assertTrue(any(c["status"] == "ok" for c in reply.tool_calls))
        self.assertIn("West", reply.text)
        self.assertIn(str(int(self.region_total("West"))), digits(reply.text))

    def test_saudi_dialect_question(self):
        reply = self.ask("كم عدد الطلبات اللي في المنطقه الغربيه؟")
        expected = len(filter_data(self.df, {"column": "region", "operator": "==", "value": "West"}))
        self.assertTrue(is_arabic(reply.text))
        self.assertIn(str(expected), digits(reply.text))

    def test_typos_and_mixed_language(self):
        reply = self.ask("wats the totl revnue for laptps في كل المناطق")
        laptops = filter_data(self.df, {"column": "product", "operator": "==", "value": "Laptop"})
        expected = int(compute_metric(laptops, "revenue", "sum")["value"])
        self.assertIn(str(expected), digits(reply.text))

    def test_follow_up_then_independent_question(self):
        self.ask("What is the total revenue in the North region?")
        reply = self.ask("and the South?")
        self.assertIn(str(int(self.region_total("South"))), digits(reply.text))
        reply = self.ask("What is the average customer rating?")
        for call in reply.tool_calls:
            self.assertFalse(call["arguments"].get("filters"), "old filter was carried over")

    def test_chart_switching(self):
        reply = self.ask("Show total revenue by category as a bar chart")
        self.assertEqual([a.data.data[0].type for a in reply.artifacts if a.kind == "chart"], ["bar"])
        reply = self.ask("make it a pie chart")
        self.assertEqual([a.data.data[0].type for a in reply.artifacts if a.kind == "chart"], ["pie"])

    def test_unknown_column_is_not_invented(self):
        reply = self.ask("What is the total profit?")
        self.assertFalse([a for a in reply.artifacts if a.kind == "metric"])
        self.assertIn("profit", reply.text.lower())


@unittest.skipUnless(LIVE, "Live Gemini tests: set RUN_LIVE_TESTS=1 and GEMINI_API_KEY to run.")
class TestGeminiLivePhase5(unittest.TestCase):
    """Arabic structure with English terms, Excel worksheets, and numerical grounding."""

    def setUp(self):
        time.sleep(3)
        self.agent = DataAnalystAgent(create_client(), retry_delay=8)
        self.memory = ConversationMemory()

    def test_arabic_sentence_with_english_terms_gets_arabic_answer(self):
        df = load_csv(ROOT / "data" / "sample_sales.csv")
        reply = self.agent.ask("كم مجموع revenue في region West؟", df, self.memory, "sales.csv")
        self.assertFalse(reply.error, reply.text)
        west = filter_data(df, {"column": "region", "operator": "==", "value": "West"})
        self.assertTrue(is_arabic(reply.text))
        self.assertIn(str(int(compute_metric(west, "revenue", "sum")["value"])), digits(reply.text))
        self.assertEqual(reply.unverified_numbers, [])

    def test_excel_worksheet_question(self):
        import io

        import pandas as pd

        from tools import load_file

        sample = load_csv(ROOT / "data" / "sample_sales.csv")
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            sample.head(3).to_excel(writer, sheet_name="Notes", index=False)
            sample.to_excel(writer, sheet_name="Orders", index=False)
        df = load_file(buffer.getvalue(), "orders.xlsx", sheet="Orders")
        reply = self.agent.ask("Which category has the highest total revenue?", df,
                               self.memory, "orders.xlsx")
        self.assertFalse(reply.error, reply.text)
        self.assertIn("Electronics", reply.text)
        self.assertEqual(reply.unverified_numbers, [])


@unittest.skipUnless(LIVE, "Live Gemini tests: set RUN_LIVE_TESTS=1 and GEMINI_API_KEY to run.")
class TestGeminiLiveMultiMeasure(unittest.TestCase):
    """The reported question: two measures in one grouped bar chart, then a follow-up."""

    def test_sales_and_profit_by_region(self):
        import pandas as pd

        from tools import aggregate_measures

        df = pd.DataFrame({
            "Region": ["West", "East", "Central", "South"] * 6,
            "Category": ["Furniture", "Technology", "Office Supplies"] * 8,
            "Sales": [float(100 + 37 * i) for i in range(24)],
            "Profit": [float(-20 + 11 * i) for i in range(24)],
        })
        agent = DataAnalystAgent(create_client(), retry_delay=8)
        memory = ConversationMemory()
        reply = agent.ask("وريني total sales و total profit لكل region في bar chart", df, memory,
                          "superstore.csv")
        self.assertFalse(reply.error, reply.text)
        charts = [a.data for a in reply.artifacts if a.kind == "chart"]
        self.assertEqual(len(charts), 1)
        self.assertEqual(sorted(t.name for t in charts[0].data), ["Profit", "Sales"])
        # Deterministic title in the question's language, naming exactly the plotted measures.
        self.assertIn(charts[0].layout.title.text, ["إجمالي Sales وإجمالي Profit حسب Region",
                                                    "إجمالي Profit وإجمالي Sales حسب Region"])
        self.assertTrue(is_arabic(reply.text))
        self.assertEqual(reply.unverified_numbers, [])
        expected = aggregate_measures(df, "Region", [{"column": "Sales", "aggregation": "sum"},
                                                     {"column": "Profit", "aggregation": "sum"}])
        west = expected[expected["Region"] == "West"].iloc[0]
        bars = {t.name: dict(zip(t.x, t.y)) for t in charts[0].data}
        self.assertEqual(bars["Sales"]["West"], west["sum_Sales"])
        self.assertEqual(bars["Profit"]["West"], west["sum_Profit"])

        time.sleep(3)
        reply = agent.ask("make it a line chart", df, memory, "superstore.csv")
        self.assertFalse(reply.error, reply.text)
        charts = [a.data for a in reply.artifacts if a.kind == "chart"]
        self.assertEqual(sorted(t.name for t in charts[-1].data), ["Profit", "Sales"])
        self.assertEqual(charts[-1].data[0].type, "scatter")  # plotly line traces


@unittest.skipUnless(LIVE, "Live Gemini tests: set RUN_LIVE_TESTS=1 and GEMINI_API_KEY to run.")
class TestGeminiLiveShortFollowUp(unittest.TestCase):
    """Short mixed request 'خليها line chart' over unordered categories."""

    def test_arabic_reply_and_caution(self):
        df = load_csv(ROOT / "data" / "sample_sales.csv")
        agent = DataAnalystAgent(create_client(), retry_delay=8)
        memory = ConversationMemory()
        reply = agent.ask("Show total revenue by region as a bar chart", df, memory, "sales.csv")
        self.assertFalse(reply.error, reply.text)
        time.sleep(3)
        reply = agent.ask("خليها line chart", df, memory, "sales.csv")
        self.assertFalse(reply.error, reply.text)
        self.assertEqual(reply.language, "Arabic")
        self.assertTrue(is_arabic(reply.text))
        charts = [a for a in reply.artifacts if a.kind == "chart"]
        self.assertEqual(len(charts), 1)
        self.assertEqual(charts[0].data.data[0].mode, "lines+markers")
        self.assertIn("ترتيب طبيعي", charts[0].note or "")  # deterministic caution under the chart
        self.assertEqual(reply.unverified_numbers, [])


if __name__ == "__main__":
    unittest.main()
