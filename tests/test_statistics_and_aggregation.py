import math

import pandas as pd

from tools import (
    ToolError,
    aggregate_by_time,
    aggregate_data,
    compute_metric,
    correlation_matrix,
    describe_categorical,
    describe_numeric,
)

from .helpers import ToolTestCase, make_sales_df


class TestStatistics(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_describe_numeric_known_values(self):
        stats = describe_numeric(self.df, "revenue")["revenue"]
        self.assertEqual(stats["count"], 8)
        self.assertEqual(stats["sum"], 3600.0)
        self.assertEqual(stats["mean"], 450.0)
        self.assertEqual(stats["median"], 450.0)
        self.assertEqual(stats["q25"], 275.0)
        self.assertEqual(stats["q75"], 625.0)
        self.assertAlmostEqual(stats["std"], 100 * math.sqrt(6), places=3)

    def test_describe_numeric_defaults_to_all_numeric_columns(self):
        self.assertEqual(sorted(describe_numeric(self.df)), ["discount", "revenue", "units"])

    def test_describe_numeric_rejects_text(self):
        with self.assertRaisesRegex(ToolError, "not numeric"):
            describe_numeric(self.df, ["region"])

    def test_describe_categorical(self):
        result = describe_categorical(self.df, "product", top_n=2)
        self.assertEqual(result["top_values"], [
            {"value": "A", "count": 4, "percent": 50.0},
            {"value": "B", "count": 2, "percent": 25.0},  # tie with C -> alphabetical
        ])
        self.assertEqual(result["other_count"], 2)
        self.assertEqual(result["unique"], 3)

    def test_correlation(self):
        result = correlation_matrix(self.df)
        self.assertAlmostEqual(result["matrix"]["units"]["revenue"], 1.0)
        self.assertAlmostEqual(result["matrix"]["discount"]["revenue"], -1.0)
        self.assertEqual(len(result["strongest_pairs"]), 3)

    def test_correlation_needs_two_columns(self):
        with self.assertRaises(ToolError):
            correlation_matrix(self.df, ["revenue"])
        with self.assertRaises(ToolError):
            correlation_matrix(self.df, method="magic")


class TestAggregation(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_sum_by_region_sorted_desc(self):
        result = aggregate_data(self.df, "region", "revenue", "sum")
        self.assertEqual(result["region"].tolist(), ["South", "East", "North"])
        self.assertEqual(result["sum_revenue"].tolist(), [1500.0, 1100.0, 1000.0])

    def test_mean_ascending_and_top_n(self):
        result = aggregate_data(self.df, "region", "revenue", "mean", sort="asc", top_n=1)
        self.assertEqual(result["region"].tolist(), ["North"])
        self.assertAlmostEqual(result["mean_revenue"].iloc[0], 1000 / 3)

    def test_count_rows_without_value_column(self):
        result = aggregate_data(self.df, "region", aggregation="count")
        # Ties (North 3, South 3) are ordered alphabetically.
        self.assertEqual(result["region"].tolist(), ["North", "South", "East"])
        self.assertEqual(result["row_count"].tolist(), [3, 3, 2])

    def test_multiple_group_columns(self):
        result = aggregate_data(self.df, ["region", "product"], "units", "sum", sort="none")
        north_a = result[(result["region"] == "North") & (result["product"] == "A")]
        self.assertEqual(north_a["sum_units"].iloc[0], 100)  # 10 + 30 + 60

    def test_aggregation_errors(self):
        with self.assertRaisesRegex(ToolError, "not numeric"):
            aggregate_data(self.df, "region", "product", "sum")
        with self.assertRaisesRegex(ToolError, "value_column is required"):
            aggregate_data(self.df, "region", aggregation="mean")
        with self.assertRaisesRegex(ToolError, "Invalid aggregation"):
            aggregate_data(self.df, "region", "revenue", "average")
        with self.assertRaises(ToolError):
            aggregate_data(self.df, "region", "region", "count")

    def test_monthly_revenue(self):
        result = aggregate_by_time(self.df, "date", "revenue", "month", "sum")
        self.assertEqual(result["period"].tolist(), ["2024-01", "2024-02", "2024-03", "2024-04"])
        self.assertEqual(result["sum_revenue"].tolist(), [300.0, 700.0, 1800.0, 800.0])

    def test_quarterly_with_text_dates(self):
        df = self.df.assign(date=self.df["date"].dt.strftime("%Y-%m-%d"))
        result = aggregate_by_time(df, "date", "revenue", "quarter")
        self.assertEqual(result["period"].tolist(), ["2024Q1", "2024Q2"])
        self.assertEqual(result["sum_revenue"].tolist(), [2800.0, 800.0])

    def test_time_count_and_invalid_dates(self):
        result = aggregate_by_time(self.df, "date", aggregation="count", frequency="year")
        self.assertEqual(result["row_count"].tolist(), [8])
        with self.assertRaisesRegex(ToolError, "valid dates"):
            aggregate_by_time(self.df, "region", "revenue")

    def test_invalid_dates_are_skipped(self):
        df = pd.DataFrame({"d": ["2024-01-01", "not a date", "2024-02-01"], "v": [1, 2, 3]})
        result = aggregate_by_time(df, "d", "v", "month")
        self.assertEqual(result["sum_v"].tolist(), [1, 3])


class TestComputeMetric(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_known_values(self):
        self.assertEqual(compute_metric(self.df, "revenue", "sum")["value"], 3600.0)
        self.assertEqual(compute_metric(self.df, "revenue", "median")["value"], 450.0)
        self.assertEqual(compute_metric(self.df, "product", "nunique")["value"], 3)
        self.assertEqual(compute_metric(self.df, aggregation="count")["value"], 8)

    def test_missing_values_are_not_zero(self):
        df = pd.DataFrame({"v": [float("nan"), float("nan")]})
        result = compute_metric(df, "v", "sum")
        self.assertIsNone(result["value"])
        self.assertEqual((result["values_used"], result["missing"]), (0, 2))

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ToolError, "not numeric"):
            compute_metric(self.df, "region", "mean")
        with self.assertRaisesRegex(ToolError, "value_column is required"):
            compute_metric(self.df, aggregation="sum")
        with self.assertRaises(ToolError):
            compute_metric(self.df, "revenue", "total")
