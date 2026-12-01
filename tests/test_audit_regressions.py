"""Regression tests for issues found in the Phase 2 correctness audit."""

import io
import math

import numpy as np
import pandas as pd

from tools import (
    ToolError,
    aggregate_by_time,
    aggregate_data,
    correlation_matrix,
    create_chart,
    describe_numeric,
    filter_data,
    load_csv,
)

from .helpers import ToolTestCase, make_sales_df


def csv(text: str) -> pd.DataFrame:
    return load_csv(io.BytesIO(text.encode("utf-8")))


def is_date(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


class TestDateDetection(ToolTestCase):
    def test_ambiguous_day_month_stays_text(self):
        df = csv("d\n01/02/2024\n03/04/2024\n")
        self.assertFalse(is_date(df["d"]))
        self.assertEqual(df["d"].tolist(), ["01/02/2024", "03/04/2024"])

    def test_day_first_resolved_consistently(self):
        # 13/02 can only be day-first, so 01/02 must be 1 February (not 2 January).
        df = csv("d\n13/02/2024\n01/02/2024\n")
        self.assertEqual(df["d"].tolist(), [pd.Timestamp("2024-02-13"), pd.Timestamp("2024-02-01")])

    def test_month_first_resolved_consistently(self):
        df = csv("d\n02/13/2024\n01/02/2024\n")
        self.assertEqual(df["d"].tolist(), [pd.Timestamp("2024-02-13"), pd.Timestamp("2024-01-02")])

    def test_iso_dates_and_datetimes_still_detected(self):
        df = csv("d,t\n2024-01-05,2024-01-05 10:30:00\n2024-12-31,2024-12-31 23:59:59\n")
        self.assertTrue(is_date(df["d"]))
        self.assertTrue(is_date(df["t"]))

    def test_identifiers_are_not_converted_to_dates(self):
        df = csv("a,b,c,d,e\n1-2,May 12,12 3,2024Q1,A1\n3-4,Jun 3,4 5,2024Q3,B2\n")
        for column in df.columns:
            with self.subTest(column=column):
                self.assertFalse(is_date(df[column]))
        self.assertEqual(df["a"].tolist(), ["1-2", "3-4"])

    def test_numeric_ids_that_look_like_dates_stay_numbers(self):
        df = csv("id\n20240101\n20240102\n")
        self.assertEqual(df["id"].tolist(), [20240101, 20240102])

    def test_time_aggregation_rejects_ambiguous_text_dates(self):
        df = pd.DataFrame({"d": ["01/02/2024", "03/04/2024"], "v": [1, 2]})
        with self.assertRaisesRegex(ToolError, "ambiguous"):
            aggregate_by_time(df, "d", "v")

    def test_time_aggregation_rejects_numeric_column(self):
        with self.assertRaisesRegex(ToolError, "numeric"):
            aggregate_by_time(make_sales_df(), "units", "revenue")

    def test_filter_requires_iso_date_values(self):
        with self.assertRaisesRegex(ToolError, "YYYY-MM-DD"):
            filter_data(make_sales_df(), {"column": "date", "operator": ">", "value": "03/04/2024"})


class TestColumnNamesAndIdentifiers(ToolTestCase):
    def test_duplicates_after_trimming_spaces_are_rejected(self):
        with self.assertRaisesRegex(ToolError, "duplicate column names: a"):
            csv("a, a\n1,2\n")

    def test_exact_duplicates_are_renamed_by_pandas(self):
        self.assertEqual(list(csv("a,a\n1,2\n").columns), ["a", "a.1"])

    def test_leading_zeros_are_preserved(self):
        df = csv("zip,id,amount,ratio\n01234,007,0,0.5\n98765,010,10,1.5\n")
        self.assertEqual(df["zip"].tolist(), ["01234", "98765"])
        self.assertEqual(df["id"].tolist(), ["007", "010"])
        # Ordinary numbers (including plain 0 and 0.5) stay numeric.
        self.assertEqual(df["amount"].tolist(), [0, 10])
        self.assertEqual(df["ratio"].tolist(), [0.5, 1.5])

    def test_leading_zeros_with_missing_values(self):
        df = csv("zip,n\n01234,1\n,2\n02345,3\n")
        self.assertEqual(df["zip"].iloc[0], "01234")
        self.assertTrue(pd.isna(df["zip"].iloc[1]))
        self.assertEqual(df["zip"].iloc[2], "02345")


class TestMissingValueAggregation(ToolTestCase):
    def setUp(self):
        self.df = pd.DataFrame({"g": ["x", "x", "y"], "v": [1.0, np.nan, np.nan]})
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_sum_of_all_missing_group_is_missing_not_zero(self):
        result = aggregate_data(self.df, "g", "v", "sum")
        self.assertEqual(result["g"].tolist(), ["x", "y"])
        self.assertEqual(result["sum_v"].iloc[0], 1.0)
        self.assertTrue(pd.isna(result["sum_v"].iloc[1]))

    def test_other_aggregations_on_all_missing_values(self):
        self.assertTrue(aggregate_data(self.df, "g", "v", "mean")["mean_v"].isna().iloc[1])
        counts = aggregate_data(self.df, "g", "v", "count", sort="none")
        self.assertEqual(counts["count_v"].tolist(), [1, 0])

    def test_describe_all_missing_column(self):
        df = pd.DataFrame({"v": [np.nan, np.nan]})
        stats = describe_numeric(df, "v")["v"]
        self.assertEqual(stats["count"], 0)
        self.assertIsNone(stats["sum"])
        self.assertIsNone(stats["mean"])

    def test_time_sum_of_all_missing_period(self):
        df = pd.DataFrame({"d": pd.to_datetime(["2024-01-01", "2024-02-01"]), "v": [5.0, np.nan]})
        result = aggregate_by_time(df, "d", "v", "month")
        self.assertEqual(result["sum_v"].iloc[0], 5.0)
        self.assertTrue(pd.isna(result["sum_v"].iloc[1]))


class TestNegativeFilters(ToolTestCase):
    def setUp(self):
        self.df = pd.DataFrame({"r": ["N", None, "S"], "n": [1.0, np.nan, 3.0]})
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def rows(self, **condition):
        return filter_data(self.df, condition)

    def test_not_equal_skips_missing_values(self):
        self.assertEqual(self.rows(column="r", operator="!=", value="N")["r"].tolist(), ["S"])
        self.assertEqual(self.rows(column="n", operator="!=", value=1)["n"].tolist(), [3.0])

    def test_not_in_skips_missing_values(self):
        self.assertEqual(self.rows(column="r", operator="not_in", value=["N"])["r"].tolist(), ["S"])
        self.assertEqual(self.rows(column="n", operator="not_in", value=[1])["n"].tolist(), [3.0])

    def test_equal_not_equal_and_is_null_cover_every_row_once(self):
        total = sum(len(self.rows(column="r", operator=op, value="N"))
                    for op in ("==", "!="))
        total += len(self.rows(column="r", operator="is_null"))
        self.assertEqual(total, len(self.df))


class TestChartAccuracy(ToolTestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "c": ["a", "a", "b"], "v": [1, 2, 10], "g": ["p", "q", "p"],
            "d": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-01"]),
        })
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def points(self, fig, trace=0):
        return dict(zip(fig.data[trace].x, fig.data[trace].y))

    def test_bar_sums_repeated_x_values(self):
        fig = create_chart(self.df, "bar", "c", "v")
        self.assertEqual(self.points(fig), {"a": 3, "b": 10})
        self.assertEqual(fig.layout.title.text, "v (sum) by c")

    def test_bar_mean_aggregation(self):
        fig = create_chart(self.df, "bar", "c", "v", aggregation="mean")
        self.assertEqual(self.points(fig), {"a": 1.5, "b": 10})

    def test_bar_with_color_has_one_value_per_group(self):
        fig = create_chart(self.df, "bar", "c", "v", color="g")
        by_name = {t.name: dict(zip(t.x, t.y)) for t in fig.data}
        self.assertEqual(by_name, {"p": {"a": 1, "b": 10}, "q": {"a": 2}})

    def test_line_has_one_sorted_point_per_x(self):
        fig = create_chart(self.df, "line", "d", "v")
        self.assertEqual(list(fig.data[0].y), [12, 1])  # 2024-01-01: 2+10, 2024-01-02: 1
        self.assertEqual(len(fig.data[0].x), 2)

    def test_line_matches_aggregate_by_time(self):
        sales = make_sales_df()
        monthly = aggregate_by_time(sales, "date", "revenue", "month")
        monthly_chart = create_chart(monthly, "line", "period", "sum_revenue")
        self.assertEqual(list(monthly_chart.data[0].y), monthly["sum_revenue"].tolist())

    def test_invalid_chart_inputs(self):
        cases = [
            (pd.DataFrame({"v": [np.nan, np.nan]}), dict(chart_type="histogram", x="v")),
            (pd.DataFrame({"c": ["a"], "v": [np.nan]}), dict(chart_type="bar", x="c", y="v")),
            (pd.DataFrame({"c": ["a", "b"], "v": [0, 0]}), dict(chart_type="pie", x="c", y="v")),
            (self.df, dict(chart_type="bar", x="c", y="v", aggregation="product")),
            (self.df, dict(chart_type="bar", x="c", y="v", aggregation="count")),
        ]
        for df, kwargs in cases:
            with self.subTest(**kwargs), self.assertRaises(ToolError):
                create_chart(df, **kwargs)


class TestCorrelationMethods(ToolTestCase):
    def test_all_methods_work_with_installed_dependencies(self):
        # a = 1,2,3,4 and b = 2,1,4,3: Pearson 0.6, Spearman 0.6, Kendall 1/3.
        df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]})
        expected = {"pearson": 0.6, "spearman": 0.6, "kendall": 1 / 3}
        for method, value in expected.items():
            with self.subTest(method=method):
                result = correlation_matrix(df, method=method)
                self.assertAlmostEqual(result["matrix"]["a"]["b"], value, places=4)

    def test_constant_column_has_no_correlation(self):
        result = correlation_matrix(pd.DataFrame({"a": [1, 2, 3], "b": [5, 5, 5]}))
        self.assertIsNone(result["matrix"]["a"]["b"])
        self.assertEqual(result["strongest_pairs"], [])
        self.assertFalse(math.isnan(result["matrix"]["a"]["a"]))
