import unittest

import pandas as pd

from dataprofiler.data_readers.structured_mixins import SpreadSheetDataMixin


class _ConcreteSpreadSheetMixin(SpreadSheetDataMixin):
    """Concrete subclass to exercise the SpreadSheetDataMixin behaviors."""

    def __init__(self, input_file_path=None, data=None, options=None):
        SpreadSheetDataMixin.__init__(
            self, input_file_path, data, options if options is not None else {}
        )
        self._data = None

    def _load_data_from_str(self, data_as_str):
        return pd.DataFrame({"col": [data_as_str]})

    def _load_data_from_file(self, input_file_path):
        return pd.DataFrame({"file": [input_file_path]})


class TestSpreadSheetDataMixinInit(unittest.TestCase):
    def test_init_with_dataframe_stores_dtypes(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        instance = _ConcreteSpreadSheetMixin(data=df)

        self.assertIsNone(instance.input_file_path)
        pd.testing.assert_series_equal(instance._original_df_dtypes, df.dtypes)
        self.assertIn("dataframe", instance._data_formats)
        self.assertEqual(instance.SAMPLES_PER_LINE_DEFAULT, int(5e9))

    def test_init_with_non_dataframe_data_leaves_dtypes_none(self):
        instance = _ConcreteSpreadSheetMixin(data="some,csv,text")
        self.assertIsNone(instance._original_df_dtypes)

    def test_init_with_no_data_and_file_path(self):
        instance = _ConcreteSpreadSheetMixin(input_file_path="/tmp/foo.csv")
        self.assertEqual(instance.input_file_path, "/tmp/foo.csv")
        self.assertIsNone(instance._original_df_dtypes)

    def test_init_registers_get_data_as_df_format(self):
        instance = _ConcreteSpreadSheetMixin()
        self.assertEqual(instance._data_formats["dataframe"], instance._get_data_as_df)


class TestSpreadSheetDataMixinLoadData(unittest.TestCase):
    def test_load_data_with_dataframe(self):
        df = pd.DataFrame({"a": [1, 2]})
        instance = _ConcreteSpreadSheetMixin()
        instance._load_data(df)
        pd.testing.assert_frame_equal(instance._data, df)

    def test_load_data_with_string_uses_load_data_from_str(self):
        instance = _ConcreteSpreadSheetMixin()
        instance._load_data("hello world")
        self.assertIsInstance(instance._data, pd.DataFrame)
        self.assertEqual(instance._data.iloc[0]["col"], "hello world")

    def test_load_data_with_input_file_path_uses_load_data_from_file(self):
        instance = _ConcreteSpreadSheetMixin(input_file_path="/tmp/something.csv")
        instance._load_data(None)
        self.assertIsInstance(instance._data, pd.DataFrame)
        self.assertEqual(instance._data.iloc[0]["file"], "/tmp/something.csv")

    def test_load_data_with_no_data_and_no_file_raises(self):
        instance = _ConcreteSpreadSheetMixin()
        with self.assertRaisesRegex(ValueError, "No data to load"):
            instance._load_data(None)

    def test_load_data_with_invalid_type_raises(self):
        instance = _ConcreteSpreadSheetMixin()
        with self.assertRaisesRegex(
            ValueError, "Input data type is not string or pandas.DataFrame"
        ):
            instance._load_data(12345)


class TestSpreadSheetDataMixinGetDataAsDf(unittest.TestCase):
    def test_get_data_as_df_returns_input(self):
        instance = _ConcreteSpreadSheetMixin()
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = instance._get_data_as_df(df)
        self.assertIs(result, df)

    def test_get_data_as_df_with_invalid_input_raises(self):
        instance = _ConcreteSpreadSheetMixin()
        with self.assertRaisesRegex(ValueError, "Data is not in a dataframe state"):
            instance._get_data_as_df("not a dataframe")

    def test_get_data_as_df_with_list_raises(self):
        instance = _ConcreteSpreadSheetMixin()
        with self.assertRaises(ValueError):
            instance._get_data_as_df([1, 2, 3])


class TestSpreadSheetDataMixinGetDataAsRecords(unittest.TestCase):
    def test_get_data_as_records_with_small_data(self):
        instance = _ConcreteSpreadSheetMixin()
        data = ["a", "b", "c"]
        result = instance._get_data_as_records(data)
        self.assertEqual(result, ["a\nb\nc"])

    def test_get_data_as_records_with_single_item(self):
        instance = _ConcreteSpreadSheetMixin()
        result = instance._get_data_as_records(["only"])
        self.assertEqual(result, ["only"])

    def test_get_data_as_records_with_smaller_per_line_limit(self):
        instance = _ConcreteSpreadSheetMixin()
        instance.SAMPLES_PER_LINE_DEFAULT = 2
        data = ["a", "b", "c", "d", "e"]
        result = instance._get_data_as_records(data)
        self.assertEqual(result, ["a\nb", "c\nd", "e"])

    def test_get_data_as_records_returns_list_of_strings(self):
        instance = _ConcreteSpreadSheetMixin()
        result = instance._get_data_as_records(["x", "y"])
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIsInstance(item, str)


class TestSpreadSheetDataMixinNotImplemented(unittest.TestCase):
    def test_load_data_from_str_is_abstract_on_base(self):
        instance = SpreadSheetDataMixin.__new__(SpreadSheetDataMixin)
        with self.assertRaises(NotImplementedError):
            instance._load_data_from_str("anything")

    def test_load_data_from_file_is_abstract_on_base(self):
        instance = SpreadSheetDataMixin.__new__(SpreadSheetDataMixin)
        with self.assertRaises(NotImplementedError):
            instance._load_data_from_file("/path")


if __name__ == "__main__":
    unittest.main()
