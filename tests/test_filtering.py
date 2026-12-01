from tools import ToolError, filter_data, get_top_n

from .helpers import ToolTestCase, make_messy_df, make_sales_df


class TestFiltering(ToolTestCase):
    def setUp(self):
        self.df = make_sales_df()
        self.original = self.df.copy()

    def tearDown(self):
        self.assertUnchanged(self.original, self.df)

    def revenues(self, conditions, match="all"):
        return filter_data(self.df, conditions, match)["revenue"].tolist()

    def test_equals(self):
        self.assertEqual(self.revenues({"column": "region", "operator": "==", "value": "North"}),
                         [100.0, 300.0, 600.0])

    def test_numeric_comparisons_accept_text_numbers(self):
        self.assertEqual(self.revenues({"column": "revenue", "operator": ">", "value": "600"}),
                         [700.0, 800.0])
        self.assertEqual(self.revenues({"column": "units", "operator": "<=", "value": 20}),
                         [100.0, 200.0])

    def test_between_is_inclusive(self):
        self.assertEqual(
            self.revenues({"column": "revenue", "operator": "between", "value": [200, 500]}),
            [200.0, 300.0, 400.0, 500.0],
        )

    def test_in_and_not_in(self):
        cond = {"column": "region", "operator": "in", "value": ["East", "South"]}
        self.assertEqual(len(filter_data(self.df, cond)), 5)
        cond["operator"] = "not_in"
        self.assertEqual(len(filter_data(self.df, cond)), 3)

    def test_contains_is_case_insensitive(self):
        self.assertEqual(len(filter_data(self.df, {"column": "region", "operator": "contains",
                                                   "value": "nor"})), 3)

    def test_date_comparison(self):
        result = filter_data(self.df, {"column": "date", "operator": ">=", "value": "2024-03-01"})
        self.assertEqual(result["revenue"].tolist(), [500.0, 600.0, 700.0, 800.0])

    def test_match_all_and_any(self):
        conditions = [
            {"column": "region", "operator": "==", "value": "North"},
            {"column": "revenue", "operator": ">", "value": 200},
        ]
        self.assertEqual(self.revenues(conditions, "all"), [300.0, 600.0])
        self.assertEqual(len(filter_data(self.df, conditions, "any")), 7)

    def test_no_matches_returns_empty_frame_with_same_columns(self):
        result = filter_data(self.df, {"column": "region", "operator": "==", "value": "West"})
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), list(self.df.columns))

    def test_null_operators(self):
        messy = make_messy_df()
        self.assertEqual(len(filter_data(messy, {"column": "score", "operator": "is_null"})), 1)
        self.assertEqual(len(filter_data(messy, {"column": "score", "operator": "not_null"})), 4)

    def test_result_is_independent_copy(self):
        result = filter_data(self.df, {"column": "region", "operator": "==", "value": "North"})
        result.loc[result.index[0], "revenue"] = -1
        self.assertEqual(self.df["revenue"].iloc[0], 100.0)

    def test_invalid_conditions(self):
        bad = [
            {"column": "region", "operator": "LIKE", "value": "N%"},
            {"column": "missing_col", "operator": "==", "value": 1},
            {"column": "revenue", "operator": ">", "value": "abc"},
            {"column": "region", "operator": ">", "value": "A"},
            {"column": "revenue", "operator": "between", "value": [500, 100]},
            {"column": "revenue", "operator": "in", "value": 5},
            {"column": "revenue", "operator": "=="},
            {"column": "date", "operator": ">", "value": "yesterday-ish"},
            "region == 'North'",  # raw expressions are never executed
        ]
        for condition in bad:
            with self.subTest(condition=condition), self.assertRaises(ToolError):
                filter_data(self.df, condition if isinstance(condition, dict) else [condition])
        with self.assertRaises(ToolError):
            filter_data(self.df, [])

    def test_top_n(self):
        self.assertEqual(get_top_n(self.df, "revenue", 3)["revenue"].tolist(), [800.0, 700.0, 600.0])
        self.assertEqual(get_top_n(self.df, "discount", 2, ascending=True)["discount"].tolist(), [1, 2])
        with self.assertRaises(ToolError):
            get_top_n(self.df, "region", 3)
        with self.assertRaises(ToolError):
            get_top_n(self.df, "revenue", 0)
