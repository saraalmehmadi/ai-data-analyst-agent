"""Regression tests for Phase 5: Excel support, structure warnings, identifier handling,
number formatting, language detection, and numerical grounding."""

import io
import tomllib
import unittest
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook

from agent import ConversationMemory, DataAnalystAgent
from agent.grounding import reply_language, ungrounded_numbers
from tools import (
    ToolError,
    check_structure,
    correlation_matrix,
    describe_numeric,
    file_type,
    list_sheets,
    load_csv,
    load_excel,
    load_file,
)
from tools.charts import PALETTE
from tools.utils import is_identifier, measure_columns
from ui.format import display_table, format_cells, format_number

from .test_agent_mocked import FakeClient, call, sales_df, text

ROOT = Path(__file__).resolve().parent.parent


def workbook_bytes(sheets: dict) -> bytes:
    """Build an .xlsx in memory. ``sheets`` maps sheet name -> list of rows."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


BOOK = workbook_bytes({
    "Sales": [["region", "zip", "date", "revenue"],
              ["North", "01234", datetime(2024, 1, 5), 100],
              ["South", "98765", datetime(2024, 2, 1), 250]],
    "Costs": [["item", "cost"], ["Rent", 50], ["Power", 20], ["Staff", 70]],
    "Empty": [],
    "Headers only": [["a", "b"]],
})


class TestExcelLoading(unittest.TestCase):
    def test_file_type_detection(self):
        self.assertEqual(file_type(BOOK, "book.xlsx"), "xlsx")
        self.assertEqual(file_type(BOOK, "renamed.csv"), "xlsx")  # content wins over name
        self.assertEqual(file_type(b"a,b\n1,2\n", "data.csv"), "csv")
        with self.assertRaisesRegex(ToolError, ".xls"):
            file_type(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", "old.xls")
        with self.assertRaisesRegex(ToolError, "not a valid Excel"):
            file_type(b"a,b\n1,2\n", "fake.xlsx")

    def test_list_sheets_in_order(self):
        self.assertEqual(list_sheets(BOOK), ["Sales", "Costs", "Empty", "Headers only"])

    def test_first_sheet_by_default_with_types_preserved(self):
        df = load_file(BOOK, "book.xlsx")
        self.assertEqual(list(df.columns), ["region", "zip", "date", "revenue"])
        self.assertEqual(df["zip"].tolist(), ["01234", "98765"])  # text cells keep leading zeros
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["date"]))
        self.assertEqual(df["revenue"].sum(), 350)

    def test_select_worksheet(self):
        df = load_file(BOOK, "book.xlsx", sheet="Costs")
        self.assertEqual(df["cost"].sum(), 140)
        self.assertEqual(len(load_excel(BOOK, "Costs")), 3)

    def test_bad_sheets_and_files(self):
        with self.assertRaisesRegex(ToolError, "not found. Available sheets: Sales"):
            load_file(BOOK, "book.xlsx", sheet="Nope")
        with self.assertRaisesRegex(ToolError, "empty"):
            load_file(BOOK, "book.xlsx", sheet="Empty")
        with self.assertRaisesRegex(ToolError, "no data rows"):
            load_file(BOOK, "book.xlsx", sheet="Headers only")
        with self.assertRaisesRegex(ToolError, "could not be opened"):
            load_file(b"PK\x03\x04 this is not really a zip file", "broken.xlsx")

    def test_mixed_type_columns_become_text(self):
        book = workbook_bytes({"S": [["code", "n"], [101, 1], ["A7", 2], [None, 3]]})
        df = load_file(book, "mixed.xlsx")
        self.assertEqual(df["code"].tolist()[:2], ["101", "A7"])
        self.assertTrue(pd.isna(df["code"].iloc[2]))

    def test_non_text_headers_become_text(self):
        book = workbook_bytes({"S": [[2023, 2024], [1, 2]]})
        self.assertEqual(list(load_file(book, "years.xlsx").columns), ["2023", "2024"])

    def test_csv_with_headers_but_no_rows(self):
        with self.assertRaisesRegex(ToolError, "no data rows"):
            load_csv(io.BytesIO(b"a,b\n"))


class TestStructureWarnings(unittest.TestCase):
    def test_clean_file_has_no_warnings(self):
        df = load_csv(ROOT / "data" / "sample_sales.csv")
        self.assertEqual(check_structure(df)["warnings"], [])

    def test_title_row_and_unnamed_columns(self):
        df = load_csv(io.BytesIO(b"Sales Report 2024,,\nregion,units,revenue\nNorth,1,10\n"))
        original = df.copy()
        warnings = check_structure(df)["warnings"]
        self.assertTrue(any("no header name" in w for w in warnings))
        pd.testing.assert_frame_equal(df, original)  # warn only, never change the data

    def test_total_rows_are_flagged(self):
        df = pd.DataFrame({"region": ["North", "South", "Grand Total"], "sales": [1, 2, 3]})
        self.assertTrue(any("total" in w for w in check_structure(df)["warnings"]))
        df = pd.DataFrame({"المنطقة": ["الشمال", "الإجمالي"], "sales": [1, 1]})
        self.assertTrue(any("total" in w for w in check_structure(df)["warnings"]))

    def test_numeric_headers_and_sparse_dashboards(self):
        df = pd.DataFrame({"100": [1, None, None], "200": [None, None, 2], "x": [None, 3, None]})
        warnings = check_structure(df)["warnings"]
        self.assertTrue(any("look like numbers" in w for w in warnings))
        self.assertTrue(any("cells are empty" in w for w in warnings))

    def test_warnings_reach_the_model(self):
        client = FakeClient(text("Note: the file contains total rows."))
        df = pd.DataFrame({"region": ["North", "Total"], "sales": [1, 1]})
        DataAnalystAgent(client, retry_delay=0).ask("Total sales?", df, ConversationMemory())
        system_prompt = client.models.requests[0][1].system_instruction
        self.assertIn("total or subtotal rows", system_prompt)


class TestIdentifiers(unittest.TestCase):
    def test_identifier_detection(self):
        df = sales_df()
        self.assertTrue(is_identifier(df, "order_id"))
        self.assertFalse(is_identifier(df, "revenue"))
        self.assertNotIn("order_id", measure_columns(df))
        ids = pd.DataFrame({"customerID": [1, 2], "Paid": [5, 6], "valid": [1, 0]})
        self.assertEqual(measure_columns(ids), ["Paid", "valid"])

    def test_default_statistics_and_correlations_skip_identifiers(self):
        df = sales_df()
        self.assertNotIn("order_id", describe_numeric(df))
        self.assertIn("order_id", describe_numeric(df, ["order_id"]))  # explicit request works
        self.assertNotIn("order_id", correlation_matrix(df)["matrix"])

    def test_only_identifiers_gives_clear_error(self):
        with self.assertRaisesRegex(ToolError, "identifier columns are excluded"):
            describe_numeric(pd.DataFrame({"order_id": [1, 2], "name": ["a", "b"]}))


class TestNumberFormatting(unittest.TestCase):
    def test_format_number(self):
        self.assertEqual(format_number(1500.0), "1,500")
        self.assertEqual(format_number(4.256), "4.26")
        self.assertEqual(format_number(75.9), "75.9")
        self.assertEqual(format_number(None), "No data")
        self.assertEqual(format_number(float("nan")), "No data")

    def test_display_table_does_not_change_data(self):
        df = pd.DataFrame({"a": [1.0, 2.0, None], "b": [1.234, 2.0, 3.5], "c": ["x", "y", "z"]})
        original = df.copy()
        shown = display_table(df)
        self.assertEqual(str(shown["a"].dtype), "Int64")
        self.assertEqual(shown["b"].tolist(), [1.23, 2.0, 3.5])
        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(format_cells(pd.DataFrame({"v": [17895.0, 75.9]}))["v"].tolist(),
                         ["17,895", "75.9"])


class TestLanguage(unittest.TestCase):
    def test_arabic_structure_with_english_terms_is_arabic(self):
        for question in ["كم مجموع revenue في North؟", "وش أعلى region من حيث sales",
                         "ابغى chart للـ revenue حسب category", "ايش الـ average rating"]:
            with self.subTest(question=question):
                self.assertEqual(reply_language(question), "Arabic")

    def test_english_questions_stay_english(self):
        for question in ["What is the totl revnue?", "show me المبيعات by region",
                         "Top 5 products by units sold"]:
            with self.subTest(question=question):
                self.assertEqual(reply_language(question), "English")

    def test_saudi_dialect_and_typos(self):
        self.assertEqual(reply_language("وش اكثر منتج مبيعا في الشرقيه"), "Arabic")
        self.assertEqual(reply_language("عطني المبيعات"), "Arabic")


class TestGrounding(unittest.TestCase):
    results = [{"value": 17895.0, "rows": [{"region": "West", "sum_revenue": 6085.0}]},
               {"value": 333.3333}, {"percent": 0.25}]

    def test_grounded_numbers_pass(self):
        answer = ("Total **17,895**; West **6,085** (2024). Average **333.33**, share 25%. "
                  "Top 3 regions.")
        self.assertEqual(ungrounded_numbers(answer, self.results + ["2024"]), [])

    def test_arabic_digits_are_understood(self):
        self.assertEqual(ungrounded_numbers("الإجمالي ١٧٬٨٩٥", self.results), [])

    def test_invented_numbers_are_flagged(self):
        self.assertEqual(ungrounded_numbers("Profit was **4,200** and 6,085.", self.results),
                         ["4,200"])

    def test_agent_flags_unverified_numbers(self):
        df = sales_df()
        memory = ConversationMemory()
        client = FakeClient(call("calculate_metric", aggregation="sum", value_column="revenue"),
                            text("Total revenue is **3,600**, up from **2,950** last year."))
        with self.assertLogs("agent.gemini_agent", "WARNING"):
            reply = DataAnalystAgent(client, retry_delay=0).ask("Total revenue?", df, memory)
        self.assertEqual(reply.unverified_numbers, ["2,950"])

        client = FakeClient(call("calculate_metric", aggregation="sum", value_column="revenue"),
                            text("إجمالي الإيرادات **3,600**."))
        reply = DataAnalystAgent(client, retry_delay=0).ask("كم مجموع revenue؟", df, memory)
        self.assertEqual(reply.unverified_numbers, [])
        self.assertEqual(reply.language, "Arabic")


class TestChartPalette(unittest.TestCase):
    def test_palette_matches_theme(self):
        config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        self.assertEqual(PALETTE[0], "#6655CC")
        self.assertEqual(PALETTE[0], config["theme"]["primaryColor"])
        self.assertEqual([c.lower() for c in config["theme"]["chartCategoricalColors"]],
                         [c.lower() for c in PALETTE])
        self.assertEqual(len(set(PALETTE)), 8)


if __name__ == "__main__":
    unittest.main()
