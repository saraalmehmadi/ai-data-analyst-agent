"""Regression tests: several measures in one question, grouped charts and titles,
suggested questions for malformed files, and RTL list alignment."""

import unittest

import pandas as pd

from agent import ConversationMemory, DataAnalystAgent, ToolExecutor
from tools import ToolError, aggregate_measures, check_structure, create_chart
from ui.assistant import STRUCTURE_QUESTIONS, suggested_questions
from ui.theme import _CSS

from .helpers import ToolTestCase, make_sales_df
from .test_agent_mocked import FakeClient, call, calls, function_results, sales_df, text, user_message

BOTH = [{"column": "revenue", "aggregation": "sum"}, {"column": "units", "aggregation": "sum"}]


class TestAggregateMeasures(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_two_sums_per_group(self):
        result = aggregate_measures(self.df, "region", BOTH)
        self.assertEqual(list(result.columns), ["region", "sum_revenue", "sum_units"])
        self.assertEqual(result["region"].tolist(), ["South", "East", "North"])  # by first measure
        self.assertEqual(result["sum_revenue"].tolist(), [1500.0, 1100.0, 1000.0])
        self.assertEqual(result["sum_units"].tolist(), [150, 110, 100])

    def test_different_aggregations(self):
        result = aggregate_measures(self.df, "region", [
            {"column": "revenue", "aggregation": "sum"},
            {"column": "units", "aggregation": "mean"},
            {"column": "product", "aggregation": "nunique"},
        ], sort="none")
        north = result[result["region"] == "North"].iloc[0]
        self.assertEqual((north["sum_revenue"], north["mean_units"], north["nunique_product"]),
                         (1000.0, 100 / 3, 1))

    def test_invalid_measures(self):
        bad = [
            [],
            [{"column": "region", "aggregation": "sum"}],          # text column
            [{"column": "profit", "aggregation": "sum"}],          # missing column
            BOTH + [{"column": "revenue", "aggregation": "sum"}],  # duplicate
            ["revenue"],                                           # not an object
        ]
        for measures in bad:
            with self.subTest(measures=measures), self.assertRaises(ToolError):
                aggregate_measures(self.df, "region", measures)
        with self.assertRaises(ToolError):
            aggregate_measures(self.df, "region", [{"column": "region", "aggregation": "count"}])


class TestGroupedCharts(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_grouped_bar_has_one_colored_series_per_measure(self):
        fig = create_chart(self.df, "bar", "region", ["revenue", "units"])
        self.assertEqual([t.name for t in fig.data], ["revenue", "units"])
        self.assertEqual(fig.layout.barmode, "group")
        self.assertNotEqual(fig.data[0].marker.color, fig.data[1].marker.color)
        self.assertTrue(fig.layout.showlegend)
        values = {t.name: dict(zip(t.x, t.y)) for t in fig.data}
        self.assertEqual(values["revenue"], {"East": 1100.0, "North": 1000.0, "South": 1500.0})
        self.assertEqual(values["units"], {"East": 110, "North": 100, "South": 150})

    def test_default_title_names_exactly_the_measures(self):
        fig = create_chart(self.df, "bar", "region", ["revenue", "units"])
        self.assertEqual(fig.layout.title.text, "revenue and units (sum) by region")
        fig = create_chart(self.df, "bar", "region", ["revenue", "units"], aggregation=["sum", "mean"])
        self.assertEqual([t.name for t in fig.data], ["sum of revenue", "mean of units"])
        self.assertEqual(fig.layout.title.text, "sum of revenue and mean of units by region")

    def test_multi_line_chart(self):
        fig = create_chart(self.df, "line", "date", ["revenue", "units"])
        self.assertEqual(len(fig.data), 2)
        self.assertEqual(len(fig.data[0].x), 8)

    def test_single_item_list_behaves_like_one_column(self):
        fig = create_chart(self.df, "bar", "region", ["revenue"], aggregation=["mean"])
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(fig.layout.title.text, "revenue (mean) by region")

    def test_invalid_multi_measure_charts(self):
        cases = [
            dict(chart_type="pie", x="region", y=["revenue", "units"]),
            dict(chart_type="scatter", x="units", y=["revenue", "discount"]),
            dict(chart_type="bar", x="region", y=["revenue", "units"], color="product"),
            dict(chart_type="bar", x="region", y=["revenue", "product"]),
            dict(chart_type="bar", x="region", y=["revenue", "units"], aggregation=["sum"] * 3),
            dict(chart_type="bar", x="region", y=["revenue", "revenue"]),
            dict(chart_type="bar", x="region", y=["region", "revenue"]),
        ]
        for kwargs in cases:
            with self.subTest(**kwargs), self.assertRaises(ToolError):
                create_chart(self.df, **kwargs)


class TestRegistryMultiMeasure(unittest.TestCase):
    def setUp(self):
        self.ex = ToolExecutor(sales_df())

    def test_group_and_aggregate_with_measures(self):
        outcome = self.ex.execute("group_and_aggregate", {"group_by": ["region"], "measures": BOTH})
        self.assertEqual(outcome.result["measures"], ["sum_revenue", "sum_units"])
        self.assertEqual(outcome.result["rows"][0], {"region": "South", "sum_revenue": 1500.0,
                                                     "sum_units": 150})
        self.assertEqual(outcome.artifacts[0].title, "Total revenue and Total units by region")

    def test_measures_and_value_column_are_exclusive(self):
        outcome = self.ex.execute("group_and_aggregate", {
            "group_by": ["region"], "measures": BOTH, "value_column": "revenue", "aggregation": "sum"})
        self.assertEqual(outcome.result["status"], "error")
        outcome = self.ex.execute("group_and_aggregate", {"group_by": ["region"]})
        self.assertEqual(outcome.result["status"], "error")  # needs a measure

    def test_chart_reports_measures_plotted(self):
        outcome = self.ex.execute("create_chart", {"chart_type": "bar", "x": "region",
                                                   "y": ["revenue", "units"]})
        self.assertEqual(outcome.result["measures_plotted"], ["revenue", "units"])
        self.assertEqual(len(outcome.result["plotted_data"]), 2)
        outcome = self.ex.execute("create_chart", {"chart_type": "bar", "x": "region", "y": "revenue"})
        self.assertEqual(outcome.result["measures_plotted"], ["revenue"])

    def test_time_chart_with_two_measures(self):
        outcome = self.ex.execute("create_chart", {"chart_type": "line", "x": "date",
                                                   "y": ["revenue", "units"], "date_frequency": "month"})
        self.assertEqual(outcome.result["measures_plotted"], ["revenue", "units"])
        revenue = dict(outcome.result["plotted_data"][0]["points"])
        self.assertEqual(revenue, {"2024-01": 300.0, "2024-02": 700.0, "2024-03": 1800.0,
                                   "2024-04": 800.0})

    def test_missing_measure_is_an_error_not_a_silent_omission(self):
        outcome = self.ex.execute("create_chart", {"chart_type": "bar", "x": "region",
                                                   "y": ["revenue", "profit"]})
        self.assertEqual(outcome.result["status"], "error")
        self.assertIn("profit", outcome.result["message"])
        self.assertEqual(outcome.artifacts, [])


class TestAgentMultiMeasure(unittest.TestCase):
    """The reported question, replayed with mocked Gemini responses."""

    def setUp(self):
        self.df = sales_df()
        self.memory = ConversationMemory()
        self.memory.ensure_dataset("sales")

    def ask(self, client, question):
        return DataAnalystAgent(client, retry_delay=0).ask(question, self.df, self.memory)

    def test_two_measures_table_and_grouped_chart_then_follow_up(self):
        client = FakeClient(
            calls(("group_and_aggregate", {"group_by": ["region"], "measures": BOTH}),
                  ("create_chart", {"chart_type": "bar", "x": "region",
                                    "y": ["revenue", "units"], "title": "الإيرادات والوحدات حسب المنطقة"})),
            text("**South** الأعلى في revenue بـ **1,500** و units بـ **150**."),
        )
        reply = self.ask(client, "وريني total revenue و total units لكل region في bar chart")
        self.assertEqual([a.kind for a in reply.artifacts], ["table", "chart"])
        self.assertEqual(list(reply.artifacts[0].data.columns), ["region", "sum_revenue", "sum_units"])
        self.assertEqual([t.name for t in reply.artifacts[1].data.data], ["revenue", "units"])
        self.assertEqual(reply.unverified_numbers, [])

        client = FakeClient(call("create_chart", chart_type="line", x="region", y=["revenue", "units"]),
                            text("Here it is as a line chart."))
        reply = self.ask(client, "make it a line chart")
        self.assertIn('"y": ["revenue", "units"]', user_message(client.models.requests[0]))
        self.assertEqual([t.name for t in reply.artifacts[0].data.data], ["revenue", "units"])
        self.assertEqual(self.memory.last_chart["arguments"]["y"], ["revenue", "units"])

    def test_failed_measure_is_reported_back_to_the_model(self):
        client = FakeClient(
            call("create_chart", chart_type="bar", x="region", y=["revenue", "profit"]),
            text("There is no profit column, so only revenue can be shown. Shall I chart revenue?"),
        )
        reply = self.ask(client, "total revenue and profit by region as a bar chart")
        sent = function_results(client.models.requests[1])[0]
        self.assertEqual(sent["status"], "error")
        self.assertIn("profit", sent["message"])
        self.assertEqual(reply.artifacts, [])


class TestSuggestionsForMalformedFiles(unittest.TestCase):
    def test_clean_file_suggestions_use_real_columns(self):
        questions = suggested_questions(make_sales_df())
        self.assertTrue(any("revenue" in q or "units" in q for q in questions))

    def test_unnamed_columns_are_never_suggested(self):
        df = make_sales_df().assign(**{"Unnamed: 7": range(8)})
        df = df[["Unnamed: 7", *make_sales_df().columns]]
        for question in suggested_questions(df):
            self.assertNotIn("Unnamed", question)

    def test_report_layout_gets_structure_questions(self):
        report = pd.DataFrame({"Sales Report 2024": ["region", "North", "South"],
                               "Unnamed: 1": ["sales", 10, 20], "Unnamed: 2": [None, None, None]})
        self.assertFalse(check_structure(report)["flat_table"])
        self.assertEqual(suggested_questions(report), STRUCTURE_QUESTIONS)
        numeric_headers = pd.DataFrame({"2021": [1, 2], "2022": [3, 4]})
        self.assertEqual(suggested_questions(numeric_headers), STRUCTURE_QUESTIONS)


class TestRtlStyles(unittest.TestCase):
    def test_rtl_list_items_are_right_to_left(self):
        css = _CSS.replace("{{", "{").replace("}}", "}")
        rule = css[css.index('[class*="st-key-rtl_"] :is(p, li, ul, ol)'):]
        rule = rule[:rule.index("}")]
        self.assertIn("direction: rtl", rule)
        self.assertIn("text-align: right", rule)
        self.assertNotIn("plaintext", rule)


if __name__ == "__main__":
    unittest.main()
