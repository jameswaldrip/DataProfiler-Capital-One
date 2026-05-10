import unittest
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from dataprofiler.profilers import FloatColumn, NumericStatsMixin
from dataprofiler.profilers.base_column_profilers import BaseColumnProfiler
from dataprofiler.profilers.profiler_options import NumericalOptions


class _ConcreteNumericColumn(NumericStatsMixin):
    """Minimal concrete NumericStatsMixin subclass for direct testing."""

    type = "concrete"

    def __init__(self, options=None):
        NumericStatsMixin.__init__(self, options=options)
        self.match_count = 0
        self.times = defaultdict(float)

    def update(self, df_series):
        return self

    def _filter_properties_w_options(self, calculations, options):
        # Delegate to BaseColumnProfiler to respect option toggles so that
        # disabled metrics are removed from __calculations.
        BaseColumnProfiler._filter_properties_w_options(calculations, options)


class TestNumericStatsMixinInit(unittest.TestCase):
    def test_default_init(self):
        column = _ConcreteNumericColumn()
        self.assertIsNone(column.min)
        self.assertIsNone(column.max)
        self.assertEqual(column.sum, np.float64(0))
        self.assertTrue(np.isnan(column._biased_variance))
        self.assertTrue(np.isnan(column._biased_skewness))
        self.assertTrue(np.isnan(column._biased_kurtosis))
        self.assertTrue(column.bias_correction)
        self.assertEqual(column._num_quantiles, 1000)
        self.assertEqual(column.num_zeros, np.int64(0))
        self.assertEqual(column.num_negatives, np.int64(0))

    def test_init_with_options_disables_bias_correction(self):
        options = NumericalOptions()
        options.bias_correction.is_enabled = False
        column = _ConcreteNumericColumn(options=options)
        self.assertFalse(column.bias_correction)

    def test_init_with_options_disables_median(self):
        options = NumericalOptions()
        options.median.is_enabled = False
        column = _ConcreteNumericColumn(options=options)
        self.assertFalse(column._median_is_enabled)

    def test_init_with_invalid_options_raises(self):
        with self.assertRaisesRegex(
            ValueError,
            "NumericalStatsMixin parameter 'options' must be of type "
            "NumericalOptions.",
        ):
            _ConcreteNumericColumn(options="not options")

    def test_init_with_int_bin_count(self):
        options = NumericalOptions()
        options.histogram_and_quantiles.bin_count_or_method = 50
        column = _ConcreteNumericColumn(options=options)
        self.assertEqual(column.user_set_histogram_bin, 50)

    def test_init_with_list_of_bin_methods(self):
        options = NumericalOptions()
        options.histogram_and_quantiles.bin_count_or_method = ["auto", "fd"]
        column = _ConcreteNumericColumn(options=options)
        self.assertEqual(column.histogram_bin_method_names, ["auto", "fd"])


class TestMergeBiasedVariance(unittest.TestCase):
    def test_merge_when_first_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_variance(
            match_count1=0,
            biased_variance1=np.nan,
            mean1=0.0,
            match_count2=5,
            biased_variance2=4.0,
            mean2=10.0,
        )
        self.assertEqual(result, 4.0)

    def test_merge_when_second_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_variance(
            match_count1=5,
            biased_variance1=2.0,
            mean1=10.0,
            match_count2=0,
            biased_variance2=np.nan,
            mean2=0.0,
        )
        self.assertEqual(result, 2.0)

    def test_merge_with_nan_variance_returns_nan(self):
        result = NumericStatsMixin._merge_biased_variance(
            match_count1=5,
            biased_variance1=np.nan,
            mean1=1.0,
            match_count2=5,
            biased_variance2=1.0,
            mean2=2.0,
        )
        self.assertTrue(np.isnan(result))

    def test_merge_matches_numpy_variance(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([5.0, 6.0, 7.0, 8.0])
        expected = np.var(np.concatenate([a, b]))
        result = NumericStatsMixin._merge_biased_variance(
            match_count1=len(a),
            biased_variance1=np.var(a),
            mean1=a.mean(),
            match_count2=len(b),
            biased_variance2=np.var(b),
            mean2=b.mean(),
        )
        self.assertAlmostEqual(result, expected, places=8)


class TestCorrectBiasVariance(unittest.TestCase):
    def test_returns_nan_for_low_match_count(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_variance(
                match_count=1, biased_variance=2.0
            )
        self.assertTrue(np.isnan(result))

    def test_returns_nan_for_none_inputs(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_variance(
                match_count=None, biased_variance=2.0
            )
        self.assertTrue(np.isnan(result))

    def test_corrects_bias_for_valid_input(self):
        # Bessel correction: n / (n-1)
        result = NumericStatsMixin._correct_bias_variance(
            match_count=10, biased_variance=4.0
        )
        self.assertAlmostEqual(result, 10 / 9 * 4.0)


class TestMergeBiasedSkewness(unittest.TestCase):
    def test_first_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_skewness(
            match_count1=0,
            biased_skewness1=np.nan,
            biased_variance1=np.nan,
            mean1=0.0,
            match_count2=5,
            biased_skewness2=0.5,
            biased_variance2=1.0,
            mean2=2.0,
        )
        self.assertEqual(result, 0.5)

    def test_second_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_skewness(
            match_count1=5,
            biased_skewness1=0.3,
            biased_variance1=1.0,
            mean1=2.0,
            match_count2=0,
            biased_skewness2=np.nan,
            biased_variance2=np.nan,
            mean2=0.0,
        )
        self.assertEqual(result, 0.3)

    def test_nan_input_returns_nan(self):
        result = NumericStatsMixin._merge_biased_skewness(
            match_count1=5,
            biased_skewness1=np.nan,
            biased_variance1=1.0,
            mean1=2.0,
            match_count2=5,
            biased_skewness2=0.3,
            biased_variance2=1.0,
            mean2=2.0,
        )
        self.assertTrue(np.isnan(result))

    def test_zero_variance_returns_zero(self):
        # When M2 == 0, skewness merge should short-circuit to 0.0.
        result = NumericStatsMixin._merge_biased_skewness(
            match_count1=3,
            biased_skewness1=0.0,
            biased_variance1=0.0,
            mean1=1.0,
            match_count2=3,
            biased_skewness2=0.0,
            biased_variance2=0.0,
            mean2=1.0,
        )
        self.assertEqual(result, 0.0)


class TestCorrectBiasSkewness(unittest.TestCase):
    def test_low_match_count_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_skewness(
                match_count=2, biased_skewness=0.5
            )
        self.assertTrue(np.isnan(result))

    def test_nan_input_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_skewness(
                match_count=10, biased_skewness=np.nan
            )
        self.assertTrue(np.isnan(result))

    def test_valid_input_returns_float(self):
        result = NumericStatsMixin._correct_bias_skewness(
            match_count=10, biased_skewness=0.5
        )
        self.assertIsInstance(float(result), float)
        self.assertFalse(np.isnan(result))


class TestMergeBiasedKurtosis(unittest.TestCase):
    def test_first_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_kurtosis(
            match_count1=0,
            biased_kurtosis1=np.nan,
            biased_skewness1=np.nan,
            biased_variance1=np.nan,
            mean1=0.0,
            match_count2=5,
            biased_kurtosis2=1.5,
            biased_skewness2=0.5,
            biased_variance2=1.0,
            mean2=2.0,
        )
        self.assertEqual(result, 1.5)

    def test_second_chunk_empty(self):
        result = NumericStatsMixin._merge_biased_kurtosis(
            match_count1=5,
            biased_kurtosis1=2.0,
            biased_skewness1=0.3,
            biased_variance1=1.0,
            mean1=2.0,
            match_count2=0,
            biased_kurtosis2=np.nan,
            biased_skewness2=np.nan,
            biased_variance2=np.nan,
            mean2=0.0,
        )
        self.assertEqual(result, 2.0)

    def test_nan_input_returns_nan(self):
        result = NumericStatsMixin._merge_biased_kurtosis(
            match_count1=5,
            biased_kurtosis1=np.nan,
            biased_skewness1=0.3,
            biased_variance1=1.0,
            mean1=2.0,
            match_count2=5,
            biased_kurtosis2=2.0,
            biased_skewness2=0.3,
            biased_variance2=1.0,
            mean2=2.0,
        )
        self.assertTrue(np.isnan(result))


class TestCorrectBiasKurtosis(unittest.TestCase):
    def test_low_match_count_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_kurtosis(
                match_count=3, biased_kurtosis=1.0
            )
        self.assertTrue(np.isnan(result))

    def test_nan_input_returns_nan(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._correct_bias_kurtosis(
                match_count=10, biased_kurtosis=np.nan
            )
        self.assertTrue(np.isnan(result))

    def test_valid_input_returns_float(self):
        result = NumericStatsMixin._correct_bias_kurtosis(
            match_count=10, biased_kurtosis=1.0
        )
        self.assertFalse(np.isnan(result))


class TestPerformTTest(unittest.TestCase):
    def test_t_test_valid_inputs_returns_filled_results(self):
        result = NumericStatsMixin._perform_t_test(
            mean1=1.0,
            var1=1.0,
            n1=10,
            mean2=2.0,
            var2=1.0,
            n2=10,
        )
        self.assertIn("t-statistic", result)
        self.assertIn("conservative", result)
        self.assertIn("welch", result)
        self.assertIsNotNone(result["t-statistic"])
        self.assertIsNotNone(result["conservative"]["p-value"])
        self.assertIsNotNone(result["welch"]["p-value"])

    def test_t_test_insufficient_sample_returns_none_fields(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._perform_t_test(
                mean1=1.0,
                var1=1.0,
                n1=1,
                mean2=2.0,
                var2=1.0,
                n2=10,
            )
        self.assertIsNone(result["t-statistic"])
        self.assertIsNone(result["conservative"]["p-value"])
        self.assertIsNone(result["welch"]["p-value"])

    def test_t_test_with_nan_inputs_returns_none(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._perform_t_test(
                mean1=np.nan,
                var1=1.0,
                n1=10,
                mean2=2.0,
                var2=1.0,
                n2=10,
            )
        self.assertIsNone(result["t-statistic"])

    def test_t_test_with_zero_variance_returns_none(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = NumericStatsMixin._perform_t_test(
                mean1=1.0,
                var1=0.0,
                n1=10,
                mean2=2.0,
                var2=0.0,
                n2=10,
            )
        self.assertIsNone(result["t-statistic"])


class TestPreprocessForCalculatePsi(unittest.TestCase):
    def test_returns_zero_zero_when_histograms_identical_range(self):
        column = _ConcreteNumericColumn()
        # When min_min_edge == max_max_edge, the helper returns (0, 0).
        self_hist = {
            "bin_counts": np.array([5, 5]),
            "bin_edges": np.array([1.0, 1.0, 1.0]),
        }
        other_hist = {
            "bin_counts": np.array([3, 7]),
            "bin_edges": np.array([1.0, 1.0, 1.0]),
        }
        result = column._preprocess_for_calculate_psi(self_hist, other_hist)
        self.assertEqual(result, (0, 0))

    def test_returns_none_when_inputs_are_none(self):
        column = _ConcreteNumericColumn()
        self_hist = {"bin_counts": None, "bin_edges": None}
        other_hist = {"bin_counts": None, "bin_edges": None}
        result = column._preprocess_for_calculate_psi(self_hist, other_hist)
        # When inputs are not np.ndarray, the helper returns the default
        # new_*_histogram dicts with bin_counts=None, bin_edges=None.
        self.assertEqual(result[0]["bin_counts"], None)
        self.assertEqual(result[0]["bin_edges"], None)


class TestCalculatePsi(unittest.TestCase):
    def test_psi_with_identical_histograms_is_zero(self):
        column = _ConcreteNumericColumn()
        hist = {
            "bin_counts": np.array([2, 3, 5, 4, 1, 2, 3, 5, 4, 1]),
            "bin_edges": np.linspace(0.0, 10.0, 11),
        }
        result = column._calculate_psi(
            self_match_count=30,
            self_histogram=hist,
            other_match_count=30,
            other_histogram=hist,
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(float(result), 0.0, places=6)

    def test_psi_with_none_histograms_returns_none(self):
        column = _ConcreteNumericColumn()
        none_hist = {"bin_counts": None, "bin_edges": None}
        result = column._calculate_psi(
            self_match_count=0,
            self_histogram=none_hist,
            other_match_count=0,
            other_histogram=none_hist,
        )
        self.assertIsNone(result)


class TestDiff(unittest.TestCase):
    def test_diff_between_two_float_columns(self):
        col_a = FloatColumn(name="a")
        col_a.update(pd.Series(["1.0", "2.0", "3.0", "4.0"]))

        col_b = FloatColumn(name="b")
        col_b.update(pd.Series(["10.0", "20.0", "30.0", "40.0"]))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            diff = col_a.diff(col_b)

        self.assertIn("min", diff)
        self.assertIn("max", diff)
        self.assertIn("sum", diff)
        self.assertIn("mean", diff)
        self.assertIn("variance", diff)
        self.assertIn("stddev", diff)
        self.assertIn("t-test", diff)
        self.assertIn("psi", diff)

    def test_diff_with_incompatible_type_raises(self):
        col = FloatColumn(name="a")
        col.update(pd.Series(["1.0", "2.0"]))

        class Other:
            pass

        with self.assertRaisesRegex(TypeError, "Unsupported operand type"):
            col.diff(Other())


class TestProfile(unittest.TestCase):
    def test_profile_returns_expected_keys(self):
        col = _ConcreteNumericColumn()
        col.min = 1.0
        col.max = 5.0
        col.sum = 15.0
        col.match_count = 5
        col.histogram_selection = "auto"
        col.histogram_methods["auto"]["histogram"] = {
            "bin_counts": np.array([1, 1, 1, 1, 1]),
            "bin_edges": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        }
        col.quantiles = {0: 2.0, 1: 3.0, 2: 4.0}

        profile = col.profile()

        expected_keys = {
            "min",
            "max",
            "mode",
            "median",
            "sum",
            "mean",
            "variance",
            "stddev",
            "skewness",
            "kurtosis",
            "histogram",
            "quantiles",
            "median_abs_deviation",
            "num_zeros",
            "num_negatives",
            "times",
        }
        self.assertTrue(expected_keys.issubset(profile.keys()))
        self.assertEqual(profile["min"], 1.0)
        self.assertEqual(profile["max"], 5.0)
        self.assertEqual(profile["sum"], 15.0)
        self.assertEqual(profile["mean"], 3.0)
        self.assertEqual(profile["num_zeros"], 0)
        self.assertEqual(profile["num_negatives"], 0)


def _build_concrete_with_histogram():
    col = _ConcreteNumericColumn()
    col.match_count = 5
    col.min = 1.0
    col.max = 5.0
    col.sum = 15.0
    col.histogram_selection = "auto"
    col.histogram_methods["auto"]["histogram"] = {
        "bin_counts": np.array([1, 1, 1, 1, 1]),
        "bin_edges": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    }
    col.quantiles = {0: 2.0, 1: 3.0, 2: 4.0}
    return col


class TestReport(unittest.TestCase):
    def test_report_returns_full_profile_by_default(self):
        col = _build_concrete_with_histogram()
        report = col.report(remove_disabled_flag=False)
        self.assertIn("min", report)
        self.assertIn("max", report)
        self.assertIn("variance", report)
        self.assertIn("histogram", report)
        self.assertIn("times", report)

    def test_report_removes_disabled_when_flag_true(self):
        options = NumericalOptions()
        options.max.is_enabled = False
        options.min.is_enabled = False
        options.variance.is_enabled = False
        options.histogram_and_quantiles.is_enabled = False

        col = _ConcreteNumericColumn(options=options)
        col.match_count = 0

        trimmed = col.report(remove_disabled_flag=True)
        for disabled_key in ("max", "min", "variance", "histogram", "quantiles"):
            self.assertNotIn(disabled_key, trimmed)

        full = col.report(remove_disabled_flag=False)
        for key in ("max", "min", "variance", "histogram", "quantiles"):
            self.assertIn(key, full)
        self.assertIn("times", full)


class TestReformatNumericStatsTypesOnSerializedProfiles(unittest.TestCase):
    def test_reformat_converts_min_and_max_to_np_float64(self):
        col = FloatColumn(name="a")
        col.update(pd.Series(["1.0", "2.0", "3.0", "4.0"]))

        # Mimic a fresh deserialization by stripping numpy types.
        col.min = float(col.min)
        col.max = float(col.max)
        col.sum = float(col.sum)
        col.num_zeros = int(col.num_zeros)
        col.num_negatives = int(col.num_negatives)
        # Stored histogram values may be lists after JSON round-trip.
        col._stored_histogram["histogram"]["bin_counts"] = list(
            col._stored_histogram["histogram"]["bin_counts"]
        )
        col._stored_histogram["histogram"]["bin_edges"] = list(
            col._stored_histogram["histogram"]["bin_edges"]
        )
        for method_key in col.histogram_methods.keys():
            method = col.histogram_methods[method_key]
            if method["histogram"]["bin_counts"] is not None:
                method["histogram"]["bin_counts"] = list(
                    method["histogram"]["bin_counts"]
                )
            if method["histogram"]["bin_edges"] is not None:
                method["histogram"]["bin_edges"] = list(
                    method["histogram"]["bin_edges"]
                )

        col._reformat_numeric_stats_types_on_serialized_profiles()

        self.assertIsInstance(col.min, np.float64)
        self.assertIsInstance(col.max, np.float64)
        self.assertIsInstance(col.sum, np.float64)
        self.assertIsInstance(col.num_zeros, np.int64)
        self.assertIsInstance(col.num_negatives, np.int64)
        self.assertIsInstance(
            col._stored_histogram["histogram"]["bin_counts"], np.ndarray
        )
        self.assertIsInstance(
            col._stored_histogram["histogram"]["bin_edges"], np.ndarray
        )


if __name__ == "__main__":
    unittest.main()
