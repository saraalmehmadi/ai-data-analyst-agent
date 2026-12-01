import json

from tools import (
    ToolError,
    check_data_quality,
    detect_outliers,
    get_column_info,
    get_dataset_overview,
    preview_rows,
)

from .helpers import ToolTestCase, make_messy_df, make_sales_df


class TestInspection(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_overview_shape_and_kinds(self):
        result = get_dataset_overview(self.df)
        self.assertEqual(result["rows"], 8)
        self.assertEqual(result["columns"], 6)
        kinds = {c["name"]: c["kind"] for c in result["column_details"]}
        self.assertEqual(kinds, {
            "date": "datetime", "region": "categorical", "product": "categorical",
            "units": "numeric", "revenue": "numeric", "discount": "numeric",
        })
        region = next(c for c in result["column_details"] if c["name"] == "region")
        self.assertEqual(region["unique"], 3)
        self.assertEqual(region["examples"], ["North", "South", "East"])

    def test_overview_is_json_serializable(self):
        json.dumps(get_dataset_overview(self.df))

    def test_column_info_numeric(self):
        info = get_column_info(self.df, "revenue")
        self.assertEqual((info["min"], info["max"], info["mean"]), (100.0, 800.0, 450.0))

    def test_column_info_categorical_top_values(self):
        info = get_column_info(self.df, "product")
        self.assertEqual(info["top_values"][0], {"value": "A", "count": 4})

    def test_column_info_datetime_range(self):
        info = get_column_info(self.df, "date")
        self.assertEqual(info["min"], "2024-01-05T00:00:00")
        self.assertEqual(info["max"], "2024-04-02T00:00:00")

    def test_preview_head_tail_sample(self):
        self.assertEqual(preview_rows(self.df, n=2)["rows"][0]["revenue"], 100.0)
        self.assertEqual(preview_rows(self.df, n=1, position="tail")["rows"][0]["revenue"], 800.0)
        first = preview_rows(self.df, n=3, position="sample")
        second = preview_rows(self.df, n=3, position="sample")
        self.assertEqual(first, second)  # fixed seed -> deterministic

    def test_unknown_column_lists_available_columns(self):
        with self.assertRaisesRegex(ToolError, "Available columns: date, region"):
            get_column_info(self.df, "sales")

    def test_invalid_inputs(self):
        with self.assertRaises(ToolError):
            get_dataset_overview("not a dataframe")
        with self.assertRaises(ToolError):
            preview_rows(self.df, n=0)
        with self.assertRaises(ToolError):
            preview_rows(self.df, position="middle")


class TestQuality(ToolTestCase):
    def setUp(self):
        self.df = make_messy_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def test_quality_report_known_issues(self):
        report = check_data_quality(self.df)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["missing_by_column"]["score"], {"count": 1, "percent": 20.0})
        self.assertEqual(report["missing_by_column"]["empty"], {"count": 5, "percent": 100.0})
        self.assertEqual(report["total_missing_cells"], 7)
        self.assertEqual(report["empty_columns"], ["empty"])
        self.assertEqual(report["constant_columns"], ["constant"])
        self.assertEqual(list(report["outliers"]), ["score"])
        self.assertFalse(report["is_clean"])
        json.dumps(report)

    def test_clean_dataset(self):
        report = check_data_quality(make_sales_df())
        self.assertTrue(report["is_clean"])
        self.assertEqual(report["issues"], [])

    def test_outliers_iqr(self):
        # Values 1, 2, 2, 100 -> Q1 1.75, Q3 26.5, IQR 24.75, upper bound 63.625
        result = detect_outliers(self.df, "score")
        self.assertEqual(result["q1"], 1.75)
        self.assertEqual(result["q3"], 26.5)
        self.assertEqual(result["upper_bound"], 63.625)
        self.assertEqual(result["outlier_values"], [100.0])

    def test_outliers_rejects_text_column_and_bad_multiplier(self):
        with self.assertRaisesRegex(ToolError, "not numeric"):
            detect_outliers(self.df, "label")
        with self.assertRaises(ToolError):
            detect_outliers(self.df, "score", multiplier=-1)
