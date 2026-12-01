import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tools import ToolError, dataframe_to_records, load_csv, to_json_safe


class TestLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name: str, content: bytes) -> Path:
        path = self.dir / name
        path.write_bytes(content)
        return path

    def test_load_from_path_and_detect_dates(self):
        path = self.write("sales.csv", b"day,city,amount\n2024-01-01,Oslo,10\n2024-01-02,Rome,20\n")
        df = load_csv(path)
        self.assertEqual(df.shape, (2, 3))
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(df["day"]))
        self.assertEqual(df["amount"].sum(), 30)

    def test_column_with_non_dates_is_left_as_text(self):
        df = load_csv(io.BytesIO(b"when,code\n2024-01-01,A1\nsoon,B2\n"))
        self.assertFalse(pd.api.types.is_datetime64_any_dtype(df["when"]))
        self.assertFalse(pd.api.types.is_datetime64_any_dtype(df["code"]))
        self.assertEqual(df["when"].tolist(), ["2024-01-01", "soon"])

    def test_latin1_upload_and_header_whitespace(self):
        df = load_csv(io.BytesIO(" name , value\nJos\xe9,1\n".encode("latin-1")))
        self.assertEqual(list(df.columns), ["name", "value"])
        self.assertEqual(df["name"].iloc[0], "Jos\xe9")

    def test_text_upload(self):
        df = load_csv(io.StringIO("a,b\n1,2\n"))
        self.assertEqual(df["b"].iloc[0], 2)

    def test_bad_files(self):
        with self.assertRaisesRegex(ToolError, "not found"):
            load_csv(self.dir / "missing.csv")
        with self.assertRaisesRegex(ToolError, "Only .csv"):
            load_csv(self.write("data.txt", b"a,b\n1,2\n"))
        with self.assertRaisesRegex(ToolError, "empty"):
            load_csv(self.write("empty.csv", b"   \n"))
        with self.assertRaises(ToolError):
            load_csv(12345)


class TestJsonSafe(unittest.TestCase):
    def test_conversions(self):
        value = {
            "int": np.int64(3), "float": np.float64(1.23456789), "nan": float("nan"),
            "nat": pd.NaT, "ts": pd.Timestamp("2024-01-02"), "bool": np.bool_(True),
            "list": [np.int32(1), None], "inf": math.inf,
        }
        result = to_json_safe(value)
        self.assertEqual(result, {
            "int": 3, "float": 1.2346, "nan": None, "nat": None,
            "ts": "2024-01-02T00:00:00", "bool": True, "list": [1, None], "inf": None,
        })
        json.dumps(result)

    def test_dataframe_to_records_truncates(self):
        df = pd.DataFrame({"a": range(5), "b": [1.5, None, 2.5, 3.5, 4.5]})
        result = dataframe_to_records(df, max_rows=2)
        self.assertEqual(result["rows"], [{"a": 0, "b": 1.5}, {"a": 1, "b": None}])
        self.assertEqual(result["total_rows"], 5)
        self.assertTrue(result["truncated"])
