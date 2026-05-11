import unittest

import numpy as np

from dataprofiler.labelers import classification_report_utils


class TestClassificationReport(unittest.TestCase):
    """Tests for ``classification_report_utils.classification_report``."""

    @classmethod
    def setUpClass(cls):
        cls.reverse_label_mapping = {
            0: "PAD",
            1: "UNKNOWN",
            2: "OTHER",
        }

    def test_classification_report(self):
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])

        expected_output = {
            "PAD": {
                "precision": 1 / 2,
                "recall": 1 / 2,
                "f1-score": 1 / 2,
                "support": 2,
            },
            "UNKNOWN": {
                "precision": 0,
                "recall": 0,
                "f1-score": 0,
                "support": 1,
            },
            "OTHER": {
                "precision": 2 / 3,
                "recall": 2 / 3,
                "f1-score": 2 / 3,
                "support": 3,
            },
            "accuracy": 0.5,
            "macro avg": {
                "precision": (1 / 2 + 2 / 3) / 3,
                "recall": (1 / 2 + 2 / 3) / 3,
                "f1-score": (1 / 2 + 2 / 3) / 3,
                "support": 6,
            },
            "weighted avg": {
                "precision": 1 / 2,
                "recall": 1 / 2,
                "f1-score": 1 / 2,
                "support": 6,
            },
        }

        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=list(self.reverse_label_mapping.keys()),
            target_names=list(self.reverse_label_mapping.values()),
            output_dict=True,
        )
        self.assertEqual(expected_output, report)

    def test_print_classification_report(self):
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])

        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=list(self.reverse_label_mapping.keys()),
            target_names=list(self.reverse_label_mapping.values()),
        )

        self.assertIn("PAD", report)
        self.assertIn("UNKNOWN", report)
        self.assertIn("OTHER", report)
        self.assertIn("weighted avg", report)
        self.assertIn("accuracy", report)
        self.assertIn("macro avg", report)
        self.assertIn("support", report)
        self.assertIn("f1-score ", report)

    def test_convert_confusion_matrix_to_MCM(self):
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])

        expected_MCM = np.array([[[3, 1], [1, 1]], [[4, 1], [1, 0]], [[2, 1], [1, 2]]])

        # np.ndarray format
        output_MCM = classification_report_utils.convert_confusion_matrix_to_MCM(
            conf_matrix
        )

        self.assertTrue(np.array_equal(expected_MCM, output_MCM))

        # also check cant take in list format
        output_MCM = classification_report_utils.convert_confusion_matrix_to_MCM(
            conf_matrix.tolist()
        )

        self.assertTrue(np.array_equal(expected_MCM, output_MCM))


class TestConvertConfusionMatrixToMCMEdgeCases(unittest.TestCase):
    """Additional edge-case tests for ``convert_confusion_matrix_to_MCM``."""

    def test_perfect_diagonal_yields_no_false_positives(self):
        """A diagonal confusion matrix should produce zero FP/FN entries."""
        conf_matrix = np.array([[3, 0, 0], [0, 2, 0], [0, 0, 1]])
        mcm = classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)

        # FP and FN are always position (0, 1) and (1, 0) per sklearn convention
        self.assertTrue(np.all(mcm[:, 0, 1] == 0))
        self.assertTrue(np.all(mcm[:, 1, 0] == 0))
        # TP entries match the diagonal
        self.assertTrue(np.array_equal(mcm[:, 1, 1], np.diag(conf_matrix)))

    def test_binary_confusion_matrix(self):
        """Binary 2x2 confusion matrices should produce a 2-class MCM tensor."""
        conf_matrix = np.array([[3, 1], [2, 4]])
        mcm = classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)
        self.assertEqual(mcm.shape, (2, 2, 2))
        # total samples preserved per sub-matrix
        total = conf_matrix.sum()
        for i in range(2):
            self.assertEqual(int(mcm[i].sum()), int(total))

    def test_single_class_matrix(self):
        """A 1x1 confusion matrix should yield a single (1, 2, 2) MCM."""
        conf_matrix = np.array([[5]])
        mcm = classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)
        self.assertEqual(mcm.shape, (1, 2, 2))
        # TP equals sole entry; FN, FP equal zero
        self.assertEqual(int(mcm[0, 1, 1]), 5)
        self.assertEqual(int(mcm[0, 0, 1]), 0)
        self.assertEqual(int(mcm[0, 1, 0]), 0)

    def test_zero_matrix(self):
        """An all-zero confusion matrix yields an all-zero MCM."""
        conf_matrix = np.zeros((3, 3), dtype=int)
        mcm = classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)
        self.assertEqual(mcm.shape, (3, 2, 2))
        self.assertTrue(np.all(mcm == 0))

    def test_returns_ndarray_for_list_input(self):
        """Passing a Python list should still return an ``np.ndarray``."""
        conf_matrix = [[1, 0], [0, 1]]
        mcm = classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)
        self.assertIsInstance(mcm, np.ndarray)


class TestClassificationReportEdgeCases(unittest.TestCase):
    """Edge-case tests for ``classification_report`` and related helpers."""

    def test_binary_classification_dict_output(self):
        """Binary confusion matrices should emit a usable dict report."""
        conf_matrix = np.array([[4, 1], [2, 3]])
        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1],
            target_names=["NEG", "POS"],
            output_dict=True,
        )
        self.assertIn("NEG", report)
        self.assertIn("POS", report)
        # In a non-multilabel binary report, "micro avg" should not appear -
        # it is reported as accuracy instead.
        self.assertIn("accuracy", report)
        self.assertIn("macro avg", report)
        self.assertIn("weighted avg", report)
        for label in ("NEG", "POS"):
            metrics = report[label]
            self.assertEqual(
                {"precision", "recall", "f1-score", "support"}, set(metrics)
            )
            # support per label is a non-negative integer
            self.assertGreaterEqual(metrics["support"], 0)

    def test_default_target_names_when_omitted(self):
        """When ``target_names`` is omitted, labels are stringified."""
        conf_matrix = np.array([[2, 0], [0, 3]])
        report = classification_report_utils.classification_report(
            conf_matrix, output_dict=True
        )
        # default target names match string(label)
        self.assertIn("0", report)
        self.assertIn("1", report)

    def test_zero_support_class_reports_zero(self):
        """A class with zero support should not crash the report."""
        # The 3rd row is all-zero -> zero support for that class
        conf_matrix = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 0]])
        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1, 2],
            target_names=["A", "B", "C"],
            output_dict=True,
        )
        # zero-support class has support 0 and zero recall (no positives)
        self.assertEqual(report["C"]["support"], 0)
        self.assertEqual(report["C"]["recall"], 0.0)

    def test_labels_subset_omits_excluded_label(self):
        """Restricting ``labels`` should change averages."""
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])
        # only score labels 0 and 2
        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 2],
            target_names=["PAD", "OTHER"],
            output_dict=True,
        )
        self.assertIn("PAD", report)
        self.assertIn("OTHER", report)
        self.assertNotIn("UNKNOWN", report)
        # macro average should equal mean of the two reported classes' f1
        expected_macro_f1 = (
            report["PAD"]["f1-score"] + report["OTHER"]["f1-score"]
        ) / 2
        self.assertAlmostEqual(report["macro avg"]["f1-score"], expected_macro_f1)

    def test_string_report_includes_all_keys(self):
        """String-format reports should include every label and average row."""
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])
        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1, 2],
            target_names=["PAD", "UNKNOWN", "OTHER"],
        )
        self.assertIsInstance(report, str)
        for token in ("PAD", "UNKNOWN", "OTHER", "macro avg", "weighted avg"):
            self.assertIn(token, report)

    def test_label_target_name_mismatch_warns(self):
        """Mismatched ``labels`` and ``target_names`` should warn, not raise."""
        conf_matrix = np.array([[1, 0], [0, 1]])
        with self.assertWarns(UserWarning):
            classification_report_utils.classification_report(
                conf_matrix,
                labels=[0, 1],
                target_names=["only_one"],
                output_dict=True,
            )

    def test_label_target_name_mismatch_when_no_labels_raises(self):
        """If labels weren't provided and target_names mismatches, raise."""
        conf_matrix = np.array([[1, 0], [0, 1]])
        with self.assertRaisesRegex(ValueError, "Number of classes"):
            classification_report_utils.classification_report(
                conf_matrix,
                target_names=["only_one"],
                output_dict=True,
            )

    def test_output_dict_accuracy_is_float(self):
        """``accuracy`` key in dict output is a float scalar, not nested dict."""
        conf_matrix = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        report = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1, 2],
            target_names=["a", "b", "c"],
            output_dict=True,
        )
        # perfect classification -> accuracy = 1.0
        self.assertIsInstance(report["accuracy"], float)
        self.assertAlmostEqual(report["accuracy"], 1.0)

    def test_digits_changes_string_formatting(self):
        """The ``digits`` parameter changes float precision in the string report."""
        conf_matrix = np.array([[1, 1], [1, 1]])
        report_low = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1],
            target_names=["A", "B"],
            digits=1,
        )
        report_high = classification_report_utils.classification_report(
            conf_matrix,
            labels=[0, 1],
            target_names=["A", "B"],
            digits=4,
        )
        self.assertIsInstance(report_low, str)
        self.assertIsInstance(report_high, str)
        # higher digits -> shows more fractional digits per value
        self.assertIn("0.5000", report_high)
        self.assertNotIn("0.5000", report_low)


class TestPrecisionRecallFscoreSupport(unittest.TestCase):
    """Tests for ``precision_recall_fscore_support`` (no-y_true/y_pred form)."""

    def _mcm(self, conf_matrix):
        return classification_report_utils.convert_confusion_matrix_to_MCM(conf_matrix)

    def test_per_class_metrics_returned_when_no_average(self):
        """When ``average=None`` we get a per-class array."""
        conf_matrix = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])
        mcm = self._mcm(conf_matrix)
        p, r, f1, s = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average=None
        )
        for arr in (p, r, f1, s):
            self.assertEqual(len(arr), 3)
        # support per class equals the row sums of the confusion matrix
        self.assertTrue(np.array_equal(s, conf_matrix.sum(axis=1)))

    def test_macro_average_equals_per_class_mean(self):
        """The macro average equals the unweighted per-class mean."""
        conf_matrix = np.array([[2, 1, 0], [0, 2, 0], [0, 1, 1]])
        mcm = self._mcm(conf_matrix)
        (
            p_none,
            r_none,
            f1_none,
            _,
        ) = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average=None
        )
        (
            p_macro,
            r_macro,
            f1_macro,
            _,
        ) = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average="macro"
        )
        self.assertAlmostEqual(float(p_macro), float(p_none.mean()))
        self.assertAlmostEqual(float(r_macro), float(r_none.mean()))
        self.assertAlmostEqual(float(f1_macro), float(f1_none.mean()))

    def test_weighted_average_uses_support_weights(self):
        """The weighted average uses per-class support as weights."""
        conf_matrix = np.array([[3, 0, 0], [0, 1, 1], [1, 0, 2]])
        mcm = self._mcm(conf_matrix)
        (
            p_none,
            r_none,
            f1_none,
            support,
        ) = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average=None
        )
        p_w, r_w, f1_w, _ = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average="weighted"
        )
        weights = support / support.sum()
        self.assertAlmostEqual(float(p_w), float((p_none * weights).sum()))
        self.assertAlmostEqual(float(r_w), float((r_none * weights).sum()))
        self.assertAlmostEqual(float(f1_w), float((f1_none * weights).sum()))

    def test_micro_average_collapses_to_accuracy_for_full_matrix(self):
        """For a square multi-class problem, micro recall equals accuracy."""
        conf_matrix = np.array([[2, 0, 0], [0, 3, 0], [0, 0, 5]])
        mcm = self._mcm(conf_matrix)
        p, r, f1, _ = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average="micro"
        )
        self.assertAlmostEqual(float(p), 1.0)
        self.assertAlmostEqual(float(r), 1.0)
        self.assertAlmostEqual(float(f1), 1.0)

    def test_invalid_beta_raises(self):
        """Beta must be strictly positive."""
        mcm = self._mcm(np.array([[1, 0], [0, 1]]))
        with self.assertRaisesRegex(ValueError, "beta should be >0"):
            classification_report_utils.precision_recall_fscore_support(
                mcm, beta=0, labels=[0, 1], average="macro"
            )

    def test_samples_average_not_supported_raises(self):
        """The 'samples' averaging mode is not supported and raises."""
        mcm = self._mcm(np.array([[1, 0], [0, 1]]))
        with self.assertRaisesRegex(ValueError, "average has to be one of"):
            classification_report_utils.precision_recall_fscore_support(
                mcm, labels=[0, 1], average="samples"
            )

    def test_weighted_average_zero_total_support_returns_zero(self):
        """When all classes have zero support, weighted returns explicit zeros."""
        mcm = self._mcm(np.zeros((3, 3), dtype=int))
        p, r, f1, support = classification_report_utils.precision_recall_fscore_support(
            mcm, labels=[0, 1, 2], average="weighted"
        )
        self.assertEqual(float(p[0]), 0.0)
        self.assertEqual(float(r[0]), 0.0)
        self.assertEqual(float(f1[0]), 0.0)
        self.assertIsNone(support)

    def test_higher_beta_emphasises_recall(self):
        """F-beta with beta>1 should be >= when recall > precision."""
        # Construct a case where recall > precision for class 0
        conf_matrix = np.array([[2, 0], [3, 1]])
        mcm = self._mcm(conf_matrix)
        # F1
        _, _, f1, _ = classification_report_utils.precision_recall_fscore_support(
            mcm, beta=1.0, labels=[0, 1], average=None
        )
        # F2 emphasises recall
        _, _, f2, _ = classification_report_utils.precision_recall_fscore_support(
            mcm, beta=2.0, labels=[0, 1], average=None
        )
        # For label 0: recall = 1.0 > precision = 0.4, so F2 > F1
        self.assertGreater(float(f2[0]), float(f1[0]))
