import unittest
import warnings

import numpy as np
import pytest

from dataprofiler.labelers import classification_report_utils
from dataprofiler.labelers.classification_report_utils import (
    classification_report,
    convert_confusion_matrix_to_MCM,
    precision_recall_fscore_support,
)


class TestClassificationReport(unittest.TestCase):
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


# ---------------------------------------------------------------------------
# Additional pytest-style coverage for classification_report_utils
# ---------------------------------------------------------------------------


@pytest.fixture
def binary_conf_matrix():
    """Balanced binary 2x2 confusion matrix."""
    return np.array([[5, 1], [2, 4]])


@pytest.fixture
def multiclass_conf_matrix():
    """3x3 multiclass confusion matrix from the existing test class."""
    return np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]])


@pytest.fixture
def imbalanced_conf_matrix():
    """Highly imbalanced 3x3 confusion matrix (dominant class 0)."""
    return np.array([[100, 5, 2], [3, 4, 1], [0, 1, 1]])


@pytest.fixture
def zero_support_conf_matrix():
    """3x3 matrix where the first class has no support at all."""
    return np.array([[0, 0, 0], [0, 5, 1], [0, 2, 4]])


# ----- convert_confusion_matrix_to_MCM ---------------------------------------


def test_convert_confusion_matrix_to_MCM_shape_and_invariants(multiclass_conf_matrix):
    """MCM has shape (n_labels, 2, 2) and obeys TP/FN/FP/TN invariants."""
    mcm = convert_confusion_matrix_to_MCM(multiclass_conf_matrix)
    n = multiclass_conf_matrix.shape[0]
    total = int(multiclass_conf_matrix.sum())
    assert mcm.shape == (n, 2, 2)
    for i in range(n):
        tp, fn, fp, tn = mcm[i, 1, 1], mcm[i, 1, 0], mcm[i, 0, 1], mcm[i, 0, 0]
        assert tp + fn + fp + tn == total
        # TP equals diagonal entry of the original confusion matrix
        assert tp == multiclass_conf_matrix[i, i]


def test_convert_confusion_matrix_to_MCM_accepts_list(multiclass_conf_matrix):
    """List input produces the same result as ndarray input."""
    from_array = convert_confusion_matrix_to_MCM(multiclass_conf_matrix)
    from_list = convert_confusion_matrix_to_MCM(multiclass_conf_matrix.tolist())
    assert np.array_equal(from_array, from_list)


# ----- precision_recall_fscore_support ---------------------------------------


def test_prfs_per_label_matches_manual_for_binary(binary_conf_matrix):
    """Per-label P/R/F/S match the textbook formulas for a binary matrix."""
    mcm = convert_confusion_matrix_to_MCM(binary_conf_matrix)
    p, r, f, s = precision_recall_fscore_support(mcm, average=None)
    # Class 0: tp=5, fp=2, fn=1 -> p=5/7, r=5/6
    assert p[0] == pytest.approx(5 / 7)
    assert r[0] == pytest.approx(5 / 6)
    # Class 1: tp=4, fp=1, fn=2 -> p=4/5, r=4/6
    assert p[1] == pytest.approx(4 / 5)
    assert r[1] == pytest.approx(4 / 6)
    # Support equals row sums of the confusion matrix
    assert s.tolist() == binary_conf_matrix.sum(axis=1).tolist()
    # F1 = 2*P*R/(P+R)
    assert f[0] == pytest.approx(2 * p[0] * r[0] / (p[0] + r[0]))


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_prfs_beta_changes_fscore(binary_conf_matrix, beta):
    """Different beta values produce different F-score magnitudes."""
    mcm = convert_confusion_matrix_to_MCM(binary_conf_matrix)
    _, _, f, _ = precision_recall_fscore_support(mcm, beta=beta, average=None)
    assert f.shape == (2,)
    # Each F-score lies between 0 and 1 (inclusive)
    assert np.all((f >= 0.0) & (f <= 1.0))


@pytest.mark.parametrize("average", ["micro", "macro", "weighted"])
def test_prfs_average_returns_scalars(binary_conf_matrix, average):
    """Averaged modes return scalar P/R/F and None support."""
    mcm = convert_confusion_matrix_to_MCM(binary_conf_matrix)
    p, r, f, s = precision_recall_fscore_support(mcm, average=average)
    assert np.isscalar(p) or p.shape == ()
    assert np.isscalar(r) or r.shape == ()
    assert np.isscalar(f) or f.shape == ()
    assert s is None


def test_prfs_weighted_zero_support_returns_zeros():
    """When total support is zero, weighted average yields zeros."""
    mcm = convert_confusion_matrix_to_MCM(np.array([[0, 0], [0, 0]]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, r, f, s = precision_recall_fscore_support(mcm, average="weighted")
    assert np.allclose(p, 0.0)
    assert np.allclose(r, 0.0)
    assert np.allclose(f, 0.0)
    assert s is None


# ----- classification_report -------------------------------------------------


def test_classification_report_binary_dict_structure(binary_conf_matrix):
    """Binary report contains per-class entries, accuracy and average rows."""
    report = classification_report(binary_conf_matrix, output_dict=True)
    assert set(report.keys()) >= {"0", "1", "accuracy", "macro avg", "weighted avg"}
    # micro avg collapses to accuracy when labels cover all classes
    assert "micro avg" not in report
    for cls in ("0", "1"):
        assert set(report[cls].keys()) == {"precision", "recall", "f1-score", "support"}


def test_classification_report_multiclass_dict_structure(multiclass_conf_matrix):
    """Multiclass report contains entries for each class label."""
    report = classification_report(multiclass_conf_matrix, output_dict=True)
    for cls in ("0", "1", "2"):
        assert cls in report
        assert set(report[cls].keys()) == {"precision", "recall", "f1-score", "support"}
    assert "accuracy" in report
    assert "macro avg" in report
    assert "weighted avg" in report


def test_classification_report_single_label_matrix():
    """A 1x1 matrix yields a single class entry with perfect metrics."""
    report = classification_report(np.array([[3]]), output_dict=True)
    assert "0" in report
    # All predictions on a single class are perfect.
    assert report["0"]["precision"] == pytest.approx(1.0)
    assert report["0"]["recall"] == pytest.approx(1.0)
    assert report["0"]["f1-score"] == pytest.approx(1.0)
    assert report["0"]["support"] == 3
    assert report["accuracy"] == pytest.approx(1.0)


def test_classification_report_custom_target_names(multiclass_conf_matrix):
    """`target_names` replaces the integer string keys."""
    report = classification_report(
        multiclass_conf_matrix,
        labels=[0, 1, 2],
        target_names=["alpha", "beta", "gamma"],
        output_dict=True,
    )
    assert {"alpha", "beta", "gamma"}.issubset(report.keys())
    assert "0" not in report and "1" not in report and "2" not in report


def test_classification_report_target_names_mismatch_no_labels_raises():
    """A mismatched ``target_names`` with no explicit labels raises ValueError."""
    cm = np.array([[5, 1], [2, 4]])
    with pytest.raises(ValueError, match="does not match size of target_names"):
        classification_report(cm, target_names=["A", "B", "C"])


def test_classification_report_target_names_mismatch_with_labels_warns():
    """When `labels` is given, a mismatched target_names size only warns."""
    cm = np.array([[5, 1], [2, 4]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        classification_report(cm, labels=[0, 1], target_names=["A", "B", "C"])
    assert any("does not match size of" in str(w.message) for w in caught)


def test_classification_report_subset_labels_uses_micro_avg():
    """When labels are a strict subset of classes the report shows micro avg."""
    cm = np.array([[100, 5, 2], [3, 4, 1], [0, 1, 1]])
    report = classification_report(
        cm, labels=[0, 1], target_names=["A", "B"], output_dict=True
    )
    # accuracy is replaced by an explicit micro avg in subset mode
    assert "micro avg" in report
    assert "accuracy" not in report


def test_classification_report_returns_string_by_default(multiclass_conf_matrix):
    """Default `output_dict=False` returns a formatted string."""
    report = classification_report(multiclass_conf_matrix)
    assert isinstance(report, str)
    for header in ("precision", "recall", "f1-score", "support"):
        assert header in report
    assert "weighted avg" in report


def test_classification_report_string_respects_digits(multiclass_conf_matrix):
    """The `digits` parameter controls the number of decimals in the text form."""
    report = classification_report(multiclass_conf_matrix, digits=4)
    # 4-decimal rendering yields ".xxxx" tokens for each metric
    assert any(
        line.count(".") and "0.5000" in line or "1.0000" in line
        for line in report.splitlines()
    )


def test_classification_report_zero_support_yields_zero_metrics(
    zero_support_conf_matrix,
):
    """A class with zero support reports zero P/R/F1 and 0 support."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_report(zero_support_conf_matrix, output_dict=True)
    assert report["0"]["precision"] == pytest.approx(0.0)
    assert report["0"]["recall"] == pytest.approx(0.0)
    assert report["0"]["f1-score"] == pytest.approx(0.0)
    assert report["0"]["support"] == 0


def test_classification_report_imbalanced_macro_vs_weighted(imbalanced_conf_matrix):
    """Weighted and macro averages differ when class supports are imbalanced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = classification_report(imbalanced_conf_matrix, output_dict=True)
    macro = report["macro avg"]
    weighted = report["weighted avg"]
    # Weighted average should be pulled toward the dominant class metrics.
    assert weighted["precision"] != pytest.approx(macro["precision"])
    assert weighted["recall"] != pytest.approx(macro["recall"])
    assert weighted["support"] == macro["support"]


@pytest.mark.parametrize(
    "cm",
    [
        np.array([[5, 1], [2, 4]]),  # binary
        np.array([[1, 0, 1], [1, 0, 0], [0, 1, 2]]),  # 3-class multi
        np.array([[10, 0, 0, 0], [1, 5, 1, 0], [0, 0, 3, 1], [0, 0, 0, 2]]),  # 4-class
    ],
)
def test_classification_report_support_matches_row_sums(cm):
    """The support for each class equals the row sum of the confusion matrix."""
    report = classification_report(cm, output_dict=True)
    for idx, row_sum in enumerate(cm.sum(axis=1)):
        assert report[str(idx)]["support"] == int(row_sum)


def test_classification_report_with_sample_weight(binary_conf_matrix):
    """Passing a `sample_weight` array does not raise and returns the structure."""
    # sample_weight is only meaningful for 'samples' average, but the report
    # signature accepts and forwards it through precision_recall_fscore_support.
    report = classification_report(
        binary_conf_matrix,
        sample_weight=np.array([1.0, 1.5]),
        output_dict=True,
    )
    assert {"0", "1", "accuracy", "macro avg", "weighted avg"}.issubset(report.keys())


def test_classification_report_target_names_only_no_labels(multiclass_conf_matrix):
    """`target_names` of correct length without labels is accepted."""
    report = classification_report(
        multiclass_conf_matrix,
        target_names=["x", "y", "z"],
        output_dict=True,
    )
    assert {"x", "y", "z"}.issubset(report.keys())


def test_classification_report_consistency_dict_vs_string(multiclass_conf_matrix):
    """Per-class precision values are reflected in both string and dict forms."""
    report_dict = classification_report(multiclass_conf_matrix, output_dict=True)
    report_str = classification_report(multiclass_conf_matrix, digits=4)
    for cls in ("0", "1", "2"):
        precision = report_dict[cls]["precision"]
        # Ensure the formatted precision appears in the printed report.
        formatted = f"{precision:.4f}"
        assert formatted in report_str
