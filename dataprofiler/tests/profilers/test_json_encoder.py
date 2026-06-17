import json
import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from dataprofiler.labelers.base_data_labeler import BaseDataLabeler
from dataprofiler.profilers import (
    FloatColumn,
    IntColumn,
    column_profile_compilers,
    profile_builder,
    profiler_options,
)
from dataprofiler.profilers.json_encoder import ProfileEncoder


class TestProfileEncoderPrimitiveTypes(unittest.TestCase):
    def test_serialize_numpy_integer(self):
        result = json.dumps(np.int64(42), cls=ProfileEncoder)
        self.assertEqual(result, "42")

    def test_serialize_numpy_int32(self):
        result = json.dumps(np.int32(7), cls=ProfileEncoder)
        self.assertEqual(result, "7")

    def test_serialize_numpy_ndarray(self):
        arr = np.array([1, 2, 3])
        result = json.dumps(arr, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), [1, 2, 3])

    def test_serialize_numpy_multidim_ndarray(self):
        arr = np.array([[1, 2], [3, 4]])
        result = json.dumps(arr, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), [[1, 2], [3, 4]])

    def test_serialize_set_converts_to_list(self):
        result = json.dumps({1, 2, 3}, cls=ProfileEncoder)
        self.assertEqual(sorted(json.loads(result)), [1, 2, 3])

    def test_serialize_pandas_timestamp_uses_isoformat(self):
        ts = pd.Timestamp("2024-01-15T10:20:30")
        result = json.dumps(ts, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), ts.isoformat())

    def test_serialize_datetime_uses_isoformat(self):
        dt = datetime(2024, 1, 15, 10, 20, 30)
        result = json.dumps(dt, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), dt.isoformat())

    def test_serialize_callable_returns_name(self):
        def my_callable():
            pass

        result = json.dumps(my_callable, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), "my_callable")

    def test_serialize_builtin_callable_returns_name(self):
        # Built-ins also have __name__.
        result = json.dumps(len, cls=ProfileEncoder)
        self.assertEqual(json.loads(result), "len")


class TestProfileEncoderProfilerObjects(unittest.TestCase):
    def test_serialize_base_column_profiler(self):
        profiler = IntColumn(name="age")
        serialized = json.dumps(profiler, cls=ProfileEncoder)
        loaded = json.loads(serialized)
        self.assertEqual(loaded["class"], "IntColumn")
        self.assertIn("data", loaded)
        self.assertIsInstance(loaded["data"], dict)

    def test_serialize_numeric_stats_subclass(self):
        # FloatColumn is a NumericStatsMixin subclass.
        profiler = FloatColumn(name="amount")
        serialized = json.dumps(profiler, cls=ProfileEncoder)
        loaded = json.loads(serialized)
        self.assertEqual(loaded["class"], "FloatColumn")
        self.assertIn("data", loaded)

    def test_serialize_compiler(self):
        compiler = column_profile_compilers.ColumnPrimitiveTypeProfileCompiler.__new__(
            column_profile_compilers.ColumnPrimitiveTypeProfileCompiler
        )
        compiler._profiles = {}
        compiler.name = "col1"
        serialized = json.dumps(compiler, cls=ProfileEncoder)
        loaded = json.loads(serialized)
        self.assertEqual(loaded["class"], "ColumnPrimitiveTypeProfileCompiler")
        self.assertIn("data", loaded)

    def test_serialize_option_class(self):
        option = profiler_options.NumericalOptions()
        serialized = json.dumps(option, cls=ProfileEncoder)
        loaded = json.loads(serialized)
        self.assertEqual(loaded["class"], "NumericalOptions")
        self.assertIn("data", loaded)


class TestProfileEncoderUnstructuredProfiler(unittest.TestCase):
    def test_unstructured_profiler_raises_not_implemented(self):
        # Bypass __init__ to avoid heavy labeler imports while still creating
        # an instance whose isinstance check matches UnstructuredProfiler.
        unstructured = profile_builder.UnstructuredProfiler.__new__(
            profile_builder.UnstructuredProfiler
        )
        with self.assertRaisesRegex(
            NotImplementedError,
            "UnstructuredProfiler serialization not supported.",
        ):
            json.dumps(unstructured, cls=ProfileEncoder)


class TestProfileEncoderBaseDataLabeler(unittest.TestCase):
    def test_serialize_base_data_labeler_with_default_model_loc(self):
        labeler = BaseDataLabeler.__new__(BaseDataLabeler)
        labeler._default_model_loc = "some_library_name"
        serialized = json.dumps(labeler, cls=ProfileEncoder)
        self.assertEqual(json.loads(serialized), {"from_library": "some_library_name"})

    def test_serialize_base_data_labeler_without_default_model_loc_raises(self):
        labeler = BaseDataLabeler.__new__(BaseDataLabeler)
        labeler._default_model_loc = None
        with self.assertRaisesRegex(ValueError, "_default_model_loc not set"):
            json.dumps(labeler, cls=ProfileEncoder)


class TestProfileEncoderDefault(unittest.TestCase):
    def test_default_falls_through_for_unsupported_type(self):
        encoder = ProfileEncoder()
        # An object that is not handled by any branch should hit the base
        # JSONEncoder.default and raise TypeError.
        class Foo:
            pass

        with self.assertRaises(TypeError):
            encoder.default(Foo())


if __name__ == "__main__":
    unittest.main()
