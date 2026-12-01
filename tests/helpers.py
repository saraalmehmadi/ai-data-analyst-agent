"""Small synthetic datasets with hand-calculated expected results."""

import unittest

import pandas as pd


def make_sales_df() -> pd.DataFrame:
    """8 sales rows. Known facts used across the tests:

    revenue      : 100..800 (step 100) -> sum 3600, mean 450, median 450
    revenue/region: North 1000 (3 rows), South 1500 (3 rows), East 1100 (2 rows)
    revenue/month : 2024-01 300, 2024-02 700, 2024-03 1800, 2024-04 800
    product counts: A 4, B 2, C 2
    units = revenue / 10 (correlation +1); discount = 8..1 (correlation -1)
    """
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-05", "2024-01-20", "2024-02-03", "2024-02-14",
            "2024-03-01", "2024-03-15", "2024-03-28", "2024-04-02",
        ]),
        "region": ["North", "South", "North", "East", "South", "North", "East", "South"],
        "product": ["A", "B", "A", "C", "B", "A", "C", "A"],
        "units": [10, 20, 30, 40, 50, 60, 70, 80],
        "revenue": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
        "discount": [8, 7, 6, 5, 4, 3, 2, 1],
    })


def make_messy_df() -> pd.DataFrame:
    """5 rows with known problems:

    - 'score' has 1 missing value and one outlier (100)
    - rows 1 and 2 are exact duplicates
    - 'constant' always equals 5
    - 'empty' is completely empty
    - 'label' has 1 missing value
    """
    return pd.DataFrame({
        "score": [1.0, 2.0, 2.0, None, 100.0],
        "label": ["x", "y", "y", "z", None],
        "constant": [5, 5, 5, 5, 5],
        "empty": [None, None, None, None, None],
    })


class ToolTestCase(unittest.TestCase):
    """Adds a check that a tool did not modify its input DataFrame."""

    def assertUnchanged(self, original: pd.DataFrame, after: pd.DataFrame) -> None:
        pd.testing.assert_frame_equal(original, after)
