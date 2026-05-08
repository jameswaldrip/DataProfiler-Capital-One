"""Extended pytest suite for classification_report_utils.

Covers convert_confusion_matrix_to_MCM, precision_recall_fscore_support,
and classification_report with edge cases, error paths, and all average modes.
"""

import warnings

import numpy as np
import pytest

from dataprofiler.labelers import classification_report_utils
from dataprofiler.labelers.classification_report_utils import (
    classification_report,
    convert_confusion_matrix_to_MCM,
    precision_recall_fscore_support,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def conf_3x3():
    """Standard 3-class confusion matrix."""
    return np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])


@pytest.fixture
def mcm_3x3(conf_3x3):
    """MCM derived from the standard 3-class confusion matrix."""
    return convert_confusion_matrix_to_MCM(conf_3x3)


@pytest.fixture
def perfect_conf():
    """Perfect classification confusion matrix (diagonal)."""
    return np.diag([5, 3, 2])


@pytest.fixture
def binary_conf():
    """Binary (2-class) confusion matrix."""
    return np.array([[4, 1], [2, 3]])


@pytest.fixture
def reverse_label_mapping():
    return {0: "PAD", 1: "UNKNOWN", 2: "OTHER"}


# ---------------------------------------------------------------------------
# TestConvertConfusionMatrixToMCM
# ---------------------------------------------------------------------------

class TestConvertConfusionMatrixToMCM:
    def test_basic_3x3(self, conf_3x3):
        expected = np.array(
            [[[3, 1], [1, 1]], [[4, 1], [1, 0]], [[2, 1], [1, 2]]]
        )
        result = convert_confusion_matrix_to_MCM(conf_3x3)
        np.testing.assert_array_equal(result, expected)

    def test_list_input(self, conf_3x3):
        result = convert_confusion_matrix_to_MCM(conf_3x3.tolist())
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, 2, 2)

    def test_identity_matrix(self):
        conf = np.eye(3, dtype=int) * 5
        mcm = convert_confusion_matrix_to_MCM(conf)
        # Perfect classification: FP=0, FN=0 for all classes
        np.testing.assert_array_equal(mcm[:, 0, 1], [0, 0, 0])  # FP
        np.testing.assert_array_equal(mcm[:, 1, 0], [0, 0, 0])  # FN
        np.testing.assert_array_equal(mcm[:, 1, 1], [5, 5, 5])  # TP

    def test_single_class(self):
        conf = np.array([[10]])
        mcm = convert_confusion_matrix_to_MCM(conf)
        assert mcm.shape == (1, 2, 2)
        assert mcm[0, 1, 1] == 10  # TP
        assert mcm[0, 0, 1] == 0   # FP
        assert mcm[0, 1, 0] == 0   # FN
        assert mcm[0, 0, 0] == 0   # TN

    def test_all_zeros(self):
        conf = np.zeros((3, 3), dtype=int)
        mcm = convert_confusion_matrix_to_MCM(conf)
        np.testing.assert_array_equal(mcm, np.zeros((3, 2, 2), dtype=np.int64))

    def test_large_matrix(self):
        n = 10
        conf = np.random.RandomState(42).randint(0, 100, size=(n, n))
        mcm = convert_confusion_matrix_to_MCM(conf)
        assert mcm.shape == (n, 2, 2)
        # Verify TN + FP + FN + TP == total samples for each class
        total = np.sum(conf)
        for i in range(n):
            assert mcm[i].sum() == total

    def test_output_dtype(self, conf_3x3):
        mcm = convert_confusion_matrix_to_MCM(conf_3x3)
        assert mcm.dtype == np.int64

    def test_asymmetric_values(self):
        conf = np.array([[0, 5], [0, 0]])
        mcm = convert_confusion_matrix_to_MCM(conf)
        # Class 0: TP=0, FN=5, FP=0, TN=0
        assert mcm[0, 1, 1] == 0   # TP
        assert mcm[0, 1, 0] == 5   # FN
        assert mcm[0, 0, 1] == 0   # FP
        # Class 1: TP=0, FN=0, FP=5, TN=0
        assert mcm[1, 1, 1] == 0   # TP
        assert mcm[1, 1, 0] == 0   # FN
        assert mcm[1, 0, 1] == 5   # FP


# ---------------------------------------------------------------------------
# TestPrecisionRecallFscoreSupport
# ---------------------------------------------------------------------------

class TestPrecisionRecallFscoreSupport:
    def test_no_average_returns_per_class(self, mcm_3x3):
        p, r, f1, s = precision_recall_fscore_support(mcm_3x3, average=None)
        assert len(p) == 3
        assert len(r) == 3
        assert len(f1) == 3
        assert len(s) == 3

    def test_no_average_values(self, mcm_3x3):
        p, r, f1, s = precision_recall_fscore_support(mcm_3x3, average=None)
        # Class 0: TP=1, pred=2, true=2 → P=0.5, R=0.5
        np.testing.assert_almost_equal(p[0], 0.5)
        np.testing.assert_almost_equal(r[0], 0.5)
        # Class 1: TP=0, pred=1, true=1 → P=0, R=0
        np.testing.assert_almost_equal(p[1], 0.0)
        np.testing.assert_almost_equal(r[1], 0.0)
        # Class 2: TP=2, pred=3, true=3 → P=2/3, R=2/3
        np.testing.assert_almost_equal(p[2], 2.0 / 3.0)
        np.testing.assert_almost_equal(r[2], 2.0 / 3.0)

    def test_micro_average(self, mcm_3x3):
        p, r, f1, s = precision_recall_fscore_support(mcm_3x3, average="micro")
        # micro: TP_total=3, pred_total=6, true_total=6
        np.testing.assert_almost_equal(p, 0.5)
        np.testing.assert_almost_equal(r, 0.5)
        assert s is None

    def test_macro_average(self, mcm_3x3):
        p, r, f1, s = precision_recall_fscore_support(mcm_3x3, average="macro")
        # macro: mean of per-class P = (0.5+0+2/3)/3
        expected_p = (0.5 + 0.0 + 2.0 / 3.0) / 3
        np.testing.assert_almost_equal(p, expected_p)
        assert s is None

    def test_weighted_average(self, mcm_3x3):
        p, r, f1, s = precision_recall_fscore_support(
            mcm_3x3, average="weighted"
        )
        # weighted by support: [2, 1, 3]
        per_p = np.array([0.5, 0.0, 2.0 / 3.0])
        support = np.array([2, 1, 3])
        expected = np.average(per_p, weights=support)
        np.testing.assert_almost_equal(p, expected)
        assert s is None

    def test_beta_parameter(self):
        # Use a confusion matrix where P != R so beta matters
        conf = np.array([[8, 2], [4, 6]])
        mcm = convert_confusion_matrix_to_MCM(conf)
        _, _, f1_b1, _ = precision_recall_fscore_support(
            mcm, beta=1.0, average=None
        )
        _, _, f2_b2, _ = precision_recall_fscore_support(
            mcm, beta=2.0, average=None
        )
        # With P != R, F-beta should differ for different beta values
        assert not np.allclose(f1_b1, f2_b2)

    def test_beta_zero_raises(self, mcm_3x3):
        with pytest.raises(ValueError, match="beta should be >0"):
            precision_recall_fscore_support(mcm_3x3, beta=0)

    def test_negative_beta_raises(self, mcm_3x3):
        with pytest.raises(ValueError, match="beta should be >0"):
            precision_recall_fscore_support(mcm_3x3, beta=-1.0)

    def test_samples_average_raises(self, mcm_3x3):
        with pytest.raises(ValueError, match="average has to be one of"):
            precision_recall_fscore_support(mcm_3x3, average="samples")

    def test_label_filtering(self, mcm_3x3):
        # Only compute for classes 0 and 2
        p, r, f1, s = precision_recall_fscore_support(
            mcm_3x3, labels=np.array([0, 2]), average=None
        )
        assert len(p) == 2
        np.testing.assert_almost_equal(p[0], 0.5)
        np.testing.assert_almost_equal(p[1], 2.0 / 3.0)

    def test_perfect_classification(self, perfect_conf):
        mcm = convert_confusion_matrix_to_MCM(perfect_conf)
        p, r, f1, s = precision_recall_fscore_support(mcm, average=None)
        np.testing.assert_array_equal(p, [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(r, [1.0, 1.0, 1.0])
        np.testing.assert_array_equal(f1, [1.0, 1.0, 1.0])

    def test_all_zero_confusion(self):
        conf = np.zeros((3, 3), dtype=int)
        mcm = convert_confusion_matrix_to_MCM(conf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, r, f1, s = precision_recall_fscore_support(mcm, average=None)
        np.testing.assert_array_equal(p, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(r, [0.0, 0.0, 0.0])

    def test_weighted_all_zero_support(self):
        conf = np.zeros((2, 2), dtype=int)
        mcm = convert_confusion_matrix_to_MCM(conf)
        p, r, f1, s = precision_recall_fscore_support(
            mcm, average="weighted"
        )
        np.testing.assert_almost_equal(p, 0.0)
        np.testing.assert_almost_equal(r, 0.0)
        assert s is None

    def test_binary_average(self):
        conf = np.array([[4, 1], [2, 3]])
        mcm = convert_confusion_matrix_to_MCM(conf)
        p, r, f1, s = precision_recall_fscore_support(
            mcm, average="binary", pos_label=1
        )
        # For binary average with pos_label=1:
        # TP=3, FP=1, FN=2
        np.testing.assert_almost_equal(p, 3.0 / 4.0)
        np.testing.assert_almost_equal(r, 3.0 / 5.0)
        assert s is None

    def test_support_values(self, mcm_3x3):
        _, _, _, s = precision_recall_fscore_support(mcm_3x3, average=None)
        # Support = TP + FN for each class
        np.testing.assert_array_equal(s, [2, 1, 3])


# ---------------------------------------------------------------------------
# TestClassificationReport
# ---------------------------------------------------------------------------

class TestClassificationReport:
    def test_output_dict_keys(self, conf_3x3, reverse_label_mapping):
        report = classification_report(
            conf_3x3,
            labels=list(reverse_label_mapping.keys()),
            target_names=list(reverse_label_mapping.values()),
            output_dict=True,
        )
        assert isinstance(report, dict)
        assert "PAD" in report
        assert "UNKNOWN" in report
        assert "OTHER" in report
        assert "accuracy" in report
        assert "macro avg" in report
        assert "weighted avg" in report

    def test_output_dict_metric_keys(self, conf_3x3, reverse_label_mapping):
        report = classification_report(
            conf_3x3,
            labels=list(reverse_label_mapping.keys()),
            target_names=list(reverse_label_mapping.values()),
            output_dict=True,
        )
        for name in ["PAD", "UNKNOWN", "OTHER"]:
            assert "precision" in report[name]
            assert "recall" in report[name]
            assert "f1-score" in report[name]
            assert "support" in report[name]

    def test_output_dict_values(self, conf_3x3, reverse_label_mapping):
        report = classification_report(
            conf_3x3,
            labels=list(reverse_label_mapping.keys()),
            target_names=list(reverse_label_mapping.values()),
            output_dict=True,
        )
        assert report["PAD"]["precision"] == pytest.approx(0.5)
        assert report["PAD"]["recall"] == pytest.approx(0.5)
        assert report["PAD"]["support"] == 2
        assert report["OTHER"]["precision"] == pytest.approx(2.0 / 3.0)
        assert report["accuracy"] == pytest.approx(0.5)

    def test_string_report_format(self, conf_3x3, reverse_label_mapping):
        report = classification_report(
            conf_3x3,
            labels=list(reverse_label_mapping.keys()),
            target_names=list(reverse_label_mapping.values()),
        )
        assert isinstance(report, str)
        assert "PAD" in report
        assert "UNKNOWN" in report
        assert "OTHER" in report
        assert "weighted avg" in report
        assert "accuracy" in report
        assert "precision" in report

    def test_custom_digits(self, conf_3x3):
        report_2 = classification_report(conf_3x3, digits=2)
        report_4 = classification_report(conf_3x3, digits=4)
        # 4-digit report should contain values with 4 decimal places
        assert "0.5000" in report_4
        # 2-digit report should contain values with 2 decimal places
        assert "0.50" in report_2

    def test_binary_classification(self, binary_conf):
        report = classification_report(binary_conf, output_dict=True)
        assert isinstance(report, dict)
        assert "accuracy" in report

    def test_no_labels_no_target_names(self, conf_3x3):
        report = classification_report(conf_3x3, output_dict=True)
        assert isinstance(report, dict)
        # Default target names should be string indices
        assert "0" in report
        assert "1" in report
        assert "2" in report

    def test_target_names_mismatch_raises(self, conf_3x3):
        # When labels are not given and target_names length doesn't match
        with pytest.raises(ValueError, match="does not match size of target_names"):
            classification_report(
                conf_3x3,
                target_names=["A", "B"],  # 2 names for 3 classes
            )

    def test_target_names_mismatch_warns(self, conf_3x3):
        # When labels ARE given and don't match target_names length
        with pytest.warns(UserWarning, match="does not match size of target_names"):
            classification_report(
                conf_3x3,
                labels=[0, 1],
                target_names=["A", "B", "C"],  # 3 names for 2 labels
            )

    def test_with_label_subset(self, conf_3x3):
        report = classification_report(
            conf_3x3,
            labels=[0, 2],
            target_names=["PAD", "OTHER"],
            output_dict=True,
        )
        assert "PAD" in report
        assert "OTHER" in report
        # With a label subset, micro is not accuracy
        assert "micro avg" in report

    def test_accuracy_is_scalar_in_dict(self, conf_3x3):
        report = classification_report(conf_3x3, output_dict=True)
        # accuracy should be a scalar, not a dict
        assert isinstance(report["accuracy"], float)

    def test_perfect_classification(self, perfect_conf):
        report = classification_report(perfect_conf, output_dict=True)
        assert report["accuracy"] == pytest.approx(1.0)

    def test_string_report_contains_all_averages(self, conf_3x3):
        report = classification_report(conf_3x3)
        assert "macro avg" in report
        assert "weighted avg" in report
        # For 3-class with all labels, micro shows as "accuracy"
        assert "accuracy" in report
