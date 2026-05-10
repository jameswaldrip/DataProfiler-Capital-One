import json
import unittest
import warnings

import pandas as pd

from dataprofiler.profilers import (
    FloatColumn,
    IntColumn,
    column_profile_compilers,
    json_decoder,
    profile_builder,
    profiler_options,
)
from dataprofiler.profilers.json_decoder import (
    get_column_profiler_class,
    get_compiler_class,
    get_option_class,
    get_profiler_class,
    get_structured_col_profiler_class,
    load_column_profile,
    load_compiler,
    load_option,
    load_profiler,
    load_structured_col_profiler,
)
from dataprofiler.profilers.json_encoder import ProfileEncoder


class TestGetColumnProfilerClass(unittest.TestCase):
    def test_valid_class_name_returns_class(self):
        result = get_column_profiler_class("IntColumn")
        self.assertIs(result, IntColumn)

    def test_valid_class_name_float_column(self):
        result = get_column_profiler_class("FloatColumn")
        self.assertIs(result, FloatColumn)

    def test_invalid_class_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid profiler class NotARealClass"):
            get_column_profiler_class("NotARealClass")


class TestGetCompilerClass(unittest.TestCase):
    def test_valid_class_name(self):
        result = get_compiler_class("ColumnPrimitiveTypeProfileCompiler")
        self.assertIs(
            result,
            column_profile_compilers.ColumnPrimitiveTypeProfileCompiler,
        )

    def test_valid_class_name_stats_compiler(self):
        result = get_compiler_class("ColumnStatsProfileCompiler")
        self.assertIs(result, column_profile_compilers.ColumnStatsProfileCompiler)

    def test_invalid_class_name_raises(self):
        with self.assertRaisesRegex(
            ValueError, "Invalid compiler class NotARealCompiler"
        ):
            get_compiler_class("NotARealCompiler")


class TestGetOptionClass(unittest.TestCase):
    def test_valid_class_name(self):
        result = get_option_class("NumericalOptions")
        self.assertIs(result, profiler_options.NumericalOptions)

    def test_valid_class_name_float_options(self):
        result = get_option_class("FloatOptions")
        self.assertIs(result, profiler_options.FloatOptions)

    def test_histogram_option_emits_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = get_option_class("HistogramOption")

        self.assertIs(result, profiler_options.HistogramAndQuantilesOption)
        self.assertTrue(any(issubclass(w.category, DeprecationWarning) for w in caught))
        self.assertTrue(any("HistogramOption" in str(w.message) for w in caught))

    def test_invalid_class_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid option class NotARealOption"):
            get_option_class("NotARealOption")


class TestGetProfilerClass(unittest.TestCase):
    def test_valid_class_name(self):
        result = get_profiler_class("StructuredProfiler")
        self.assertIs(result, profile_builder.StructuredProfiler)

    def test_invalid_class_name_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid profiler class NotAProfiler"):
            get_profiler_class("NotAProfiler")


class TestGetStructuredColProfilerClass(unittest.TestCase):
    def test_valid_class_name(self):
        result = get_structured_col_profiler_class("StructuredColProfiler")
        self.assertIs(result, profile_builder.StructuredColProfiler)

    def test_invalid_class_name_raises(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid structured col profiler class NotAStructuredCol",
        ):
            get_structured_col_profiler_class("NotAStructuredCol")


class TestLoadColumnProfile(unittest.TestCase):
    def test_load_int_column_profile(self):
        profiler = IntColumn(name="my_int_col")
        profiler.update(pd.Series(["1", "2", "3", "4"]))

        serialized = json.dumps(profiler, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_profiler = load_column_profile(loaded_dict)

        self.assertIsInstance(loaded_profiler, IntColumn)
        self.assertEqual(loaded_profiler.name, "my_int_col")
        self.assertEqual(loaded_profiler.match_count, profiler.match_count)
        self.assertEqual(loaded_profiler.min, profiler.min)
        self.assertEqual(loaded_profiler.max, profiler.max)

    def test_load_float_column_profile(self):
        profiler = FloatColumn(name="my_float_col")
        profiler.update(pd.Series(["1.5", "2.5", "3.5"]))

        serialized = json.dumps(profiler, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_profiler = load_column_profile(loaded_dict)

        self.assertIsInstance(loaded_profiler, FloatColumn)
        self.assertEqual(loaded_profiler.name, "my_float_col")
        self.assertEqual(loaded_profiler.match_count, profiler.match_count)


class TestLoadCompiler(unittest.TestCase):
    def test_load_primitive_type_compiler(self):
        df = pd.Series(["1", "2", "3"], name="col1")
        compiler = column_profile_compilers.ColumnPrimitiveTypeProfileCompiler(df)

        serialized = json.dumps(compiler, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_compiler = load_compiler(loaded_dict)

        self.assertIsInstance(
            loaded_compiler,
            column_profile_compilers.ColumnPrimitiveTypeProfileCompiler,
        )
        self.assertEqual(loaded_compiler.name, compiler.name)


class TestLoadOption(unittest.TestCase):
    def test_load_numerical_options(self):
        option = profiler_options.NumericalOptions()
        option.bias_correction.is_enabled = False

        serialized = json.dumps(option, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_option = load_option(loaded_dict)

        self.assertIsInstance(loaded_option, profiler_options.NumericalOptions)
        self.assertEqual(
            loaded_option.bias_correction.is_enabled,
            option.bias_correction.is_enabled,
        )

    def test_load_float_options(self):
        option = profiler_options.FloatOptions()
        serialized = json.dumps(option, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_option = load_option(loaded_dict)

        self.assertIsInstance(loaded_option, profiler_options.FloatOptions)


class TestLoadProfiler(unittest.TestCase):
    def test_load_structured_profiler(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        options = profiler_options.ProfilerOptions()
        options.set({"*.is_enabled": False})
        # Re-enable just the most basic option to keep the test light.
        options.set({"data_labeler.is_enabled": False})

        profiler = profile_builder.StructuredProfiler(df, options=options)

        serialized = json.dumps(profiler, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded_profiler = load_profiler(loaded_dict)

        self.assertIsInstance(loaded_profiler, profile_builder.StructuredProfiler)
        self.assertEqual(loaded_profiler.total_samples, profiler.total_samples)


class TestLoadStructuredColProfiler(unittest.TestCase):
    def test_load_structured_col_profiler(self):
        series = pd.Series(["1", "2", "3"], name="col1")
        options = profiler_options.StructuredOptions()
        options.data_labeler.is_enabled = False

        col_profiler = profile_builder.StructuredColProfiler(
            df_series=series, options=options
        )

        serialized = json.dumps(col_profiler, cls=ProfileEncoder)
        loaded_dict = json.loads(serialized)
        loaded = load_structured_col_profiler(loaded_dict)

        self.assertIsInstance(loaded, profile_builder.StructuredColProfiler)
        self.assertEqual(loaded.name, col_profiler.name)


class TestRegistries(unittest.TestCase):
    def test_profiles_registry_contains_expected_classes(self):
        self.assertIn("IntColumn", json_decoder._profiles)
        self.assertIn("FloatColumn", json_decoder._profiles)
        self.assertIn("CategoricalColumn", json_decoder._profiles)

    def test_compilers_registry_contains_expected_classes(self):
        self.assertIn("ColumnPrimitiveTypeProfileCompiler", json_decoder._compilers)

    def test_options_registry_contains_histogram_alias(self):
        self.assertIn("HistogramOption", json_decoder._options)


if __name__ == "__main__":
    unittest.main()
