import plotly.graph_objects as go
import pandas as pd

from tools import ToolError, create_chart
from tools.charts import PALETTE

from .helpers import ToolTestCase, make_sales_df


class TestCharts(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_every_chart_type_builds(self):
        cases = [
            ("bar", "region", "revenue"),
            ("bar", "region", None),
            ("line", "date", "revenue"),
            ("scatter", "units", "revenue"),
            ("histogram", "revenue", None),
            ("box", "revenue", "region"),
            ("pie", "product", "revenue"),
            ("pie", "product", None),
        ]
        for chart_type, x, y in cases:
            with self.subTest(chart_type=chart_type, y=y):
                fig = create_chart(self.df, chart_type, x, y)
                self.assertIsInstance(fig, go.Figure)
                self.assertGreater(len(fig.data), 0)

    def test_bar_count_values(self):
        fig = create_chart(self.df, "bar", "product")
        self.assertEqual(dict(zip(fig.data[0].x, fig.data[0].y)), {"A": 4, "B": 2, "C": 2})
        self.assertEqual(fig.layout.title.text, "Count by product")

    def test_color_split_uses_palette_in_order(self):
        fig = create_chart(self.df, "line", "date", "revenue", color="region", title="Trend")
        self.assertEqual(len(fig.data), 3)
        self.assertEqual([t.line.color for t in fig.data], PALETTE[:3])
        self.assertEqual(fig.layout.title.text, "Trend")

    def test_pie_folds_small_slices_into_other(self):
        df = pd.DataFrame({"cat": [f"c{i}" for i in range(10)], "value": range(10, 0, -1)})
        fig = create_chart(df, "pie", "cat", "value")
        labels = list(fig.data[0].labels)
        self.assertEqual(len(labels), 8)
        self.assertEqual(labels[-1], "Other")
        self.assertEqual(fig.data[0].values[-1], 3 + 2 + 1)
        self.assertEqual(sum(fig.data[0].values), 55)

    def test_invalid_charts(self):
        bad = [
            dict(chart_type="radar", x="region", y="revenue"),
            dict(chart_type="bar", x="region", y="product"),
            dict(chart_type="line", x="date", y=None),
            dict(chart_type="scatter", x="region", y="revenue"),
            dict(chart_type="histogram", x="region"),
            dict(chart_type="bar", x="nope", y="revenue"),
            dict(chart_type="bar", x="revenue", y="revenue"),
            dict(chart_type="box", x="revenue", y="units"),
            dict(chart_type="pie", x="region", y="revenue", color="product"),
        ]
        for kwargs in bad:
            with self.subTest(**kwargs), self.assertRaises(ToolError):
                create_chart(self.df, **kwargs)

    def test_too_many_color_groups(self):
        df = pd.DataFrame({"x": range(10), "y": range(10), "g": [str(i) for i in range(10)]})
        with self.assertRaisesRegex(ToolError, "at most 8"):
            create_chart(df, "scatter", "x", "y", color="g")

    def test_negative_values_rejected_for_pie(self):
        df = pd.DataFrame({"cat": ["a", "b"], "value": [5, -1]})
        with self.assertRaisesRegex(ToolError, "negative"):
            create_chart(df, "pie", "cat", "value")
